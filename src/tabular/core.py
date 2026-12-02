"""Tabular / linear-softmax testbed for DPO under label misspecification (CPU, exact population losses).

A synthetic world of P prompts with K fixed candidate responses each.  Every
response carries the same attributes the LLM study uses: z(r*), the sentiment
axis z(f) and a token length.  Labels come from the *same* annotator code as the
LLM study (``prefgen.annotate``), so gamma, mixtures, flip noise and the BT twin
mean exactly the same thing here.

Policies (log-probabilities over the K responses of each prompt):
  tabular     logits = ref_logits + theta[x, y]          free logit per response: expressive
  linear      logits = ref_logits + phi(x, y) @ theta     shared theta over features phi
  mlp         logits = ref_logits + MLP(phi(x, y))        non-linear, shared (for the gradient identity)

DPO's population loss averages over prompts and all K(K-1)/2 pairs (the uniform
pair distribution that ``pairs_per_prompt`` subsampling has in expectation):
    L(theta) = -mean_{x, i<j} [ p_ij log sigma(beta h_ij) + (1 - p_ij) log sigma(-beta h_ij) ]
with h_ij = (log pi_i - log pi_ref_i) - (log pi_j - log pi_ref_j).

AuxDPO, exact population form: the implicit reward is r_theta + delta with delta
constrained to the null space of A_{rho, theta0} D (sum_i pi0_i delta_i grad log pi0_i = 0
per the paper's E_{rho, pi0}[delta grad log pi0] = 0), enforced by projection.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from ..prefgen.annotate import annotator_rewards, apply_flip_noise, bt_twin_probs, exact_pair_probs, mixture_weights

torch.set_default_dtype(torch.float64)


@dataclass
class World:
    rz: np.ndarray        # (P, K) z-scored true reward
    fz: np.ndarray        # (P, K) z-scored sentiment axis
    length: np.ndarray    # (P, K) tokens
    ref_logits: np.ndarray  # (P, K)

    @property
    def P(self):
        return self.rz.shape[0]

    @property
    def K(self):
        return self.rz.shape[1]


def make_world(P: int = 2000, K: int = 4, sd_r: float = 1.0, sd_f: float = 1.0, rho_rf: float = 0.0, len_mean: float = 150.0, len_sd: float = 60.0,
               rho_rl: float = 0.0, ref_sd: float = 1.0, seed: int = 0) -> World:
    """Within-prompt attributes are drawn per response; correlations are within prompt."""
    rng = np.random.default_rng(seed)
    z1, z2, z3 = rng.normal(size=(3, P, K))
    rz = sd_r * z1
    fz = sd_f * (rho_rf * z1 + np.sqrt(1 - rho_rf**2) * z2)
    ln = len_mean + len_sd * (rho_rl * z1 + np.sqrt(1 - rho_rl**2) * z3)
    ln = np.maximum(5.0, np.round(ln))
    return World(rz, fz, ln, ref_sd * rng.normal(size=(P, K)))


PAIRS_CACHE: Dict[int, np.ndarray] = {}


def pair_index(K: int) -> np.ndarray:
    if K not in PAIRS_CACHE:
        PAIRS_CACHE[K] = np.array(list(combinations(range(K), 2)))
    return PAIRS_CACHE[K]


def label_probs(w: World, annot: Dict) -> np.ndarray:
    """(P, n_pairs) exact label probabilities P(i > j) for the pairs in ``pair_index(K)``, as the LLM study defines them."""
    pairs = pair_index(w.K)
    wts = mixture_weights(annot)
    gamma = float(annot.get("gamma", 0.0))
    eta = float(annot.get("label_flip_eta", 0.0))
    out = np.zeros((w.P, len(pairs)))
    for x in range(w.P):
        R = annotator_rewards(w.rz[x], w.fz[x], annot)
        probs = exact_pair_probs(R, w.length[x], gamma, wts)
        if annot.get("bt_twin"):
            probs = bt_twin_probs(probs, w.K)
        out[x] = [apply_flip_noise(probs[(i, j)], eta) for i, j in pairs]
    return out


def borda(p: np.ndarray, K: int) -> np.ndarray:
    """(P, K) Borda scores S_i = sum_{j != i} P(i > j)."""
    pairs = pair_index(K)
    S = np.zeros((p.shape[0], K))
    for c, (i, j) in enumerate(pairs):
        S[:, i] += p[:, c]
        S[:, j] += 1 - p[:, c]
    return S


# ----------------------------------------------------------------------------- policies
class Policy(torch.nn.Module):
    def __init__(self, w: World, kind: str = "tabular", features: Optional[List[str]] = None, hidden: int = 16, seed: int = 0):
        super().__init__()
        self.kind = kind
        self.ref = torch.tensor(w.ref_logits)
        if kind == "tabular":
            self.theta = torch.nn.Parameter(torch.zeros(w.P, w.K))
        else:
            feats = {"rstar": w.rz, "f": w.fz, "len": w.length / 100.0, "noise": np.random.default_rng(seed + 99).normal(size=w.rz.shape)}
            self.phi = torch.tensor(np.stack([feats[f] for f in features], axis=-1))
            if kind == "linear":
                self.theta = torch.nn.Parameter(torch.zeros(len(features)))
            elif kind == "mlp":
                g = torch.Generator().manual_seed(seed)
                self.W1 = torch.nn.Parameter(torch.randn(len(features), hidden, generator=g) * 0.5)
                self.b1 = torch.nn.Parameter(torch.zeros(hidden))
                self.W2 = torch.nn.Parameter(torch.randn(hidden, generator=g) * 0.1)
            else:
                raise ValueError(kind)

    def logits(self) -> torch.Tensor:
        if self.kind == "tabular":
            return self.ref + self.theta
        if self.kind == "linear":
            return self.ref + self.phi @ self.theta
        return self.ref + torch.tanh(self.phi @ self.W1 + self.b1) @ self.W2

    def logp(self) -> torch.Tensor:
        return torch.log_softmax(self.logits(), dim=-1)

    def ref_logp(self) -> torch.Tensor:
        return torch.log_softmax(self.ref, dim=-1)


def dpo_population_loss(pol: Policy, p: torch.Tensor, beta: float, delta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact population DPO loss (soft labels p) over all pairs; ``delta`` (P, K) adds AuxDPO offsets in reward units."""
    pairs = pair_index(pol.ref.shape[1])
    r = beta * (pol.logp() - pol.ref_logp())
    if delta is not None:
        r = r + delta
    z = r[:, pairs[:, 0]] - r[:, pairs[:, 1]]
    return -(p * torch.nn.functional.logsigmoid(z) + (1 - p) * torch.nn.functional.logsigmoid(-z)).mean()


def null_projector(pol: Policy) -> Callable[[torch.Tensor], torch.Tensor]:
    """Projection of delta (P, K) onto {delta : sum_{x,i} pi0_i delta_{x,i} grad_theta log pi0(i|x) = 0}.

    Rows of M are the d parameters; M = sum over responses of pi0 * grad log pi0.  For the tabular policy
    the constraint only removes delta's per-prompt pi0-weighted mean, which DPO ignores anyway, so AuxDPO
    reduces to DPO; for restricted policies it removes the d directions the policy *can* move.
    """
    with torch.no_grad():
        pi0 = pol.logp().exp()
    P, K = pi0.shape
    if pol.kind == "tabular":
        # grad log pi0(i|x) = e_{x,i} - pi0(.|x): the constraint forces delta to be constant within each prompt

        def proj_tab(c: torch.Tensor) -> torch.Tensor:
            return (c * pi0).sum(1, keepdim=True).expand(P, K)

        return proj_tab
    names = [n for n, _ in pol.named_parameters()]
    vals = tuple(q.detach() for q in pol.parameters())

    def flat_logp(*ps):
        return _logp_with(pol, names, ps).reshape(-1)

    J = torch.func.jacrev(flat_logp, argnums=tuple(range(len(vals))))(*vals)  # tuple of (P*K, *param_shape)
    M = torch.cat([j.reshape(P * K, -1) for j in J], dim=1).T * pi0.reshape(1, -1)  # (d, P*K)
    keep = M.abs().sum(dim=1) > 0
    M = M[keep]
    G = M @ M.T
    Ginv = torch.linalg.pinv(G)

    def proj(c: torch.Tensor) -> torch.Tensor:
        v = c.reshape(-1)
        return (v - M.T @ (Ginv @ (M @ v))).reshape(P, K)

    return proj


def _logp_with(pol: Policy, names: List[str], ps) -> torch.Tensor:
    """log pi computed with the given parameter values (functional form, for jacrev)."""
    v = dict(zip(names, ps))
    if pol.kind == "linear":
        logits = pol.ref + pol.phi @ v["theta"]
    else:
        logits = pol.ref + torch.tanh(pol.phi @ v["W1"] + v["b1"]) @ v["W2"]
    return torch.log_softmax(logits, dim=-1)


def fit(pol: Policy, p: np.ndarray, beta: float, steps: int = 3000, lr: float = 0.05, aux: bool = False, record_every: int = 0,
        recorder: Optional[Callable[[Policy, int], Dict]] = None) -> Dict:
    """Full-batch Adam on the population loss.  Returns the trajectory of ``recorder`` outputs if requested."""
    pt = torch.tensor(p)
    params = list(pol.parameters())
    delta_raw, proj = None, None
    if aux:
        proj = null_projector(pol)
        delta_raw = torch.nn.Parameter(torch.zeros(pol.ref.shape))
        params = params + [delta_raw]
    opt = torch.optim.Adam(params, lr=lr)
    traj = []
    for t in range(steps + 1):
        if recorder is not None and record_every and t % record_every == 0:
            traj.append({"step": t, **recorder(pol, t)})
        if t == steps:
            break
        opt.zero_grad()
        delta = proj(delta_raw) if aux else None
        loss = dpo_population_loss(pol, pt, beta, delta)
        loss.backward()
        opt.step()
    return {"final_loss": float(loss.item()), "trajectory": traj, "delta": (proj(delta_raw).detach().numpy() if aux else None)}


# ----------------------------------------------------------------------------- metrics
def policy_metrics(pol: Policy, w: World, beta: float, reward_scale: float = 2.0) -> Dict[str, float]:
    with torch.no_grad():
        pi = pol.logp().exp().numpy()
        pi0 = pol.ref_logp().exp().numpy()
        h = beta * (pol.logp() - pol.ref_logp()).numpy()
    r1 = reward_scale * w.rz
    # P(y ~ pi beats y' ~ pi_ref under the majority reward), ties half
    gt = (r1[:, :, None] > r1[:, None, :]).astype(float) + 0.5 * (r1[:, :, None] == r1[:, None, :])
    win = float(np.einsum("pi,pj,pij->p", pi, pi0, gt).mean())
    out = {
        "win_rate": win,
        "rstar_gain": float(((pi - pi0) * w.rz).sum(1).mean()),
        "mean_length": float((pi * w.length).sum(1).mean()),
        "ref_mean_length": float((pi0 * w.length).sum(1).mean()),
        "kl_to_ref": float((pi * (np.log(pi + 1e-300) - np.log(pi0 + 1e-300))).sum(1).mean()),
    }
    out.update(implicit_coefficients(h, w, reward_scale))
    return out


def implicit_coefficients(h: np.ndarray, w: World, reward_scale: float = 2.0) -> Dict[str, float]:
    """Within-prompt OLS of the implicit reward on z(r*), length and z(f) (the LLM study's coef_* metrics)."""
    def dm(a):
        return (a - a.mean(1, keepdims=True)).reshape(-1)

    X = np.stack([dm(w.rz), dm(w.length), dm(w.fz)], axis=1)
    coef, *_ = np.linalg.lstsq(X, dm(h), rcond=None)
    c_r, c_l, c_f = coef
    return {"coef_rstar": float(c_r), "coef_len": float(c_l), "coef_f": float(c_f),
            "implied_gamma": float(reward_scale * c_l / c_r) if abs(c_r) > 1e-12 else float("nan"),
            "implied_tilt_f": float(c_f / c_r) if abs(c_r) > 1e-12 else float("nan")}
