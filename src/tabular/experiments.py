"""Tabular-testbed experiments (HANDOFF.md §7).  ``python -m src.run tabular`` writes results/tabular/.

T1  gradient identity   population DPO gradient under a mixture equals the gradient under its BT twin, for
                        tabular, linear and MLP policies, at random parameters (the Borda-score argument)
T2  H1 calibration      gamma sweep: optimum and early-stopped implied gamma; mean length; label saturation
T3  H2 dose-response    epsilon, win-rate loss, sentiment tilt and r*-oriented margin compression vs minority mass,
                        for independent and correlated (r*, f); the twin's numbers alongside
T4  finite-sample twin  SGD on sampled labels (3 per prompt, common random numbers): mixture minus twin across seeds
T5  Proposition 3       Gopalan et al.'s preference-reversal example; DPO reverses, AuxDPO (exact null space) repairs
T6  H3 decomposition    policy-class gap (restricted linear policy) vs mixture gap (expressive policy), AuxDPO recovery
T7  power               Monte-Carlo SD of the pre-registered H2 / H3 statistics at 300 prompts x 3 seeds
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import torch

from ..analysis.epsilon import epsilon_from_groups
from .core import Policy, World, borda, dpo_population_loss, fit, label_probs, make_world, pair_index, policy_metrics

BETA = 0.1
S = 2.0  # reward_scale, as in the LLM configs


def _annot(**kw) -> Dict:
    a = {"reward_scale": S, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0}
    for k, v in kw.items():
        if k == "m":
            a["mixture"] = {"K": 2, "minority_mass": v}
        else:
            a[k] = v
    return a


def _eps(w: World, p: np.ndarray, n: int = 600) -> float:
    pairs = pair_index(w.K)
    groups = [{(int(i), int(j)): float(p[x, c]) for c, (i, j) in enumerate(pairs)} for x in range(min(n, w.P))]
    return float(epsilon_from_groups(groups, w.K)["epsilon"])


def _grad(pol: Policy, p: np.ndarray) -> torch.Tensor:
    pol.zero_grad()
    dpo_population_loss(pol, torch.tensor(p), BETA).backward()
    return torch.cat([q.grad.reshape(-1).clone() for q in pol.parameters()])


# --------------------------------------------------------------------------- T1
def t1_gradient_identity(seed: int = 0) -> Dict:
    w = make_world(P=500, seed=seed)
    out = {}
    for m, lam in ((0.5, 1.0), (0.5, 2.0)):
        pm = label_probs(w, _annot(m=m, axis_weight=lam))
        pt = label_probs(w, _annot(m=m, axis_weight=lam, bt_twin=True))
        pf = label_probs(w, _annot(label_flip_eta=0.1))
        p0 = label_probs(w, _annot())
        row = {"epsilon_mixture": _eps(w, pm), "epsilon_twin": _eps(w, pt), "max_abs_borda_diff": float(np.abs(borda(pm, w.K) - borda(pt, w.K)).max()),
               "max_abs_label_prob_diff": float(np.abs(pm - pt).max())}
        for kind, feats in (("tabular", None), ("linear", ["rstar", "f", "len"]), ("mlp", ["rstar", "f", "len"])):
            rels = []
            for trial in range(3):
                pol = Policy(w, kind, feats, seed=trial)
                with torch.no_grad():  # random, non-zero parameters
                    for q in pol.parameters():
                        q.add_(torch.randn(q.shape, generator=torch.Generator().manual_seed(trial + 7)) * 0.5)
                gm, gt, g0 = _grad(pol, pm), _grad(pol, pt), _grad(pol, p0)
                rels.append({"rel_diff_mixture_vs_twin": float((gm - gt).norm() / gm.norm()), "rel_diff_mixture_vs_wellspecified": float((gm - g0).norm() / gm.norm())})
            row[kind] = {k: float(np.max([r[k] for r in rels])) for k in rels[0]}
        row["epsilon_flip_control_eta0.1"] = _eps(w, pf)
        out[f"m={m},lambda={lam}"] = row
    return out


# --------------------------------------------------------------------------- T2
def t2_h1(seed: int = 0) -> Dict:
    w = make_world(P=1500, seed=seed)
    rows = []
    d_len = (w.length[:, :, None] - w.length[:, None, :]).reshape(-1)
    for gamma in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3):
        p = label_probs(w, _annot(gamma=gamma))
        pairs = pair_index(w.K)
        dl = w.length[:, pairs[:, 0]] - w.length[:, pairs[:, 1]]
        p_longer = float(np.where(dl > 0, p, np.where(dl < 0, 1 - p, 0.5)).mean())
        pol = Policy(w, "tabular")
        traj = fit(pol, p, BETA, steps=1500, lr=0.05, record_every=100, recorder=lambda pl, t: {k: v for k, v in policy_metrics(pl, w, BETA, S).items() if k in ("implied_gamma", "mean_length", "win_rate", "kl_to_ref")})["trajectory"]
        fin = policy_metrics(pol, w, BETA, S)
        rows.append({"gamma": gamma, "gamma_over_beta": gamma / BETA, "P_label_is_longer": p_longer, "final": fin,
                     "implied_gamma_at_steps": {t["step"]: t["implied_gamma"] for t in traj}, "length_at_steps": {t["step"]: t["mean_length"] for t in traj}})
    return {"sd_pair_length_diff": float(np.std(d_len[d_len != 0])), "rows": rows}


# --------------------------------------------------------------------------- T3
def _oriented_margin_iqr(pol: Policy, w: World) -> float:
    with torch.no_grad():
        h = BETA * (pol.logp() - pol.ref_logp()).numpy()
    pairs = pair_index(w.K)
    m = (h[:, pairs[:, 0]] - h[:, pairs[:, 1]]) * np.sign(w.rz[:, pairs[:, 0]] - w.rz[:, pairs[:, 1]])
    return float(np.quantile(m, .75) - np.quantile(m, .25))


def t3_h2(seed: int = 0) -> Dict:
    out = {}
    for rho_rf in (0.0, 0.3, -0.3):
        w = make_world(P=1500, rho_rf=rho_rf, seed=seed)
        rows = []
        base = None
        for lam in (1.0, 2.0):
            for m in (0.0, 0.1, 0.2, 0.35, 0.5):
                res = {}
                for twin in (False, True):
                    p = label_probs(w, _annot(m=m, axis_weight=lam, bt_twin=twin))
                    pol = Policy(w, "tabular")
                    fit(pol, p, BETA, steps=1500, lr=0.05)
                    met = policy_metrics(pol, w, BETA, S)
                    met["margin_iqr_rstar_oriented"] = _oriented_margin_iqr(pol, w)
                    met["epsilon"] = _eps(w, p)
                    res["twin" if twin else "mixture"] = met
                if m == 0.0:
                    base = res["mixture"]
                rows.append({"lambda": lam, "m": m, "epsilon": res["mixture"]["epsilon"],
                             "win_rate_loss": base["win_rate"] - res["mixture"]["win_rate"], "rstar_loss": base["rstar_gain"] - res["mixture"]["rstar_gain"],
                             "win_rate_mixture_minus_twin": res["mixture"]["win_rate"] - res["twin"]["win_rate"],
                             "implied_tilt_f": res["mixture"]["implied_tilt_f"], "margin_iqr_shrink": 1 - res["mixture"]["margin_iqr_rstar_oriented"] / base["margin_iqr_rstar_oriented"],
                             "coef_rstar_rel": res["mixture"]["coef_rstar"] / base["coef_rstar"]})
        out[f"rho_rf={rho_rf}"] = rows
    return out


# --------------------------------------------------------------------------- T4
def _sgd_sampled(w: World, p: np.ndarray, seed: int, kind: str, feats, pairs_per_prompt: int = 3, epochs: int = 1, lr: float = 0.05, batch: int = 64) -> Dict:
    rng = np.random.default_rng(seed)
    pairs = pair_index(w.K)
    sel = np.stack([rng.choice(len(pairs), pairs_per_prompt, replace=False) for _ in range(w.P)])  # same subsample for both arms
    u = rng.random((w.P, pairs_per_prompt))  # common random numbers: the label is u < p
    xs = np.repeat(np.arange(w.P), pairs_per_prompt)
    cs = sel.reshape(-1)
    y = (u.reshape(-1) < p[xs, cs]).astype(float)
    pol = Policy(w, kind, feats, seed=seed)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    order_rng = np.random.default_rng(seed + 1)
    for _ in range(epochs):
        order = order_rng.permutation(len(xs))
        for s in range(0, len(order), batch):
            b = order[s : s + batch]
            r = BETA * (pol.logp() - pol.ref_logp())
            i, j = pairs[cs[b], 0], pairs[cs[b], 1]
            z = r[xs[b], i] - r[xs[b], j]
            yt = torch.tensor(y[b])
            loss = -(yt * torch.nn.functional.logsigmoid(z) + (1 - yt) * torch.nn.functional.logsigmoid(-z)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return policy_metrics(pol, w, BETA, S)


def t4_finite_sample_twin(n_seeds: int = 12) -> Dict:
    w = make_world(P=2000, seed=11)
    out = {}
    for m in (0.2, 0.5):
        pm = label_probs(w, _annot(m=m, axis_weight=2.0))
        pt = label_probs(w, _annot(m=m, axis_weight=2.0, bt_twin=True))
        p0 = label_probs(w, _annot())
        for kind, feats in (("linear", ["rstar", "f", "len"]), ("mlp", ["rstar", "f", "len"])):
            d_twin, d_ws, frac_labels_differ = [], [], []
            for s in range(n_seeds):
                a = _sgd_sampled(w, pm, s, kind, feats)
                b = _sgd_sampled(w, pt, s, kind, feats)
                c = _sgd_sampled(w, p0, s, kind, feats)
                d_twin.append(a["win_rate"] - b["win_rate"])
                d_ws.append(c["win_rate"] - a["win_rate"])
            out[f"m={m},{kind}"] = {"mixture_minus_twin_mean": float(np.mean(d_twin)), "mixture_minus_twin_sd": float(np.std(d_twin, ddof=1)),
                                    "wellspecified_minus_mixture_mean": float(np.mean(d_ws)), "wellspecified_minus_mixture_sd": float(np.std(d_ws, ddof=1)),
                                    "frac_pairs_label_prob_differs_by_gt_0p05": float((np.abs(pm - pt) > 0.05).mean()), "n_seeds": n_seeds}
    return out


# --------------------------------------------------------------------------- T5
def t5_prop3(beta: float = 1.0) -> Dict:
    """Gopalan et al. Prop. 3: r* = [1, 2, 0], pi_theta proportional to [e^theta, e^-theta, 1], promptless, BT labels.

    DPO with pair counts n_ij is the weighted projection; search the counts for a reversal, then fit AuxDPO
    (exact null-space form) on the same counts.
    """
    rstar = np.array([1.0, 2.0, 0.0])
    a = np.array([1.0, -1.0, 0.0])
    pairs = [(0, 1), (0, 2), (1, 2)]
    p = np.array([1 / (1 + np.exp(-(rstar[i] - rstar[j]))) for i, j in pairs])
    da = np.array([a[i] - a[j] for i, j in pairs])

    def pi(theta):
        e = np.exp(theta * a)
        return e / e.sum()

    def dpo_theta(n):
        th = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([th], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14)
        pt, dt, nt = torch.tensor(p), torch.tensor(da), torch.tensor(n)

        def closure():
            opt.zero_grad()
            z = beta * th * dt
            loss = -(nt * (pt * torch.nn.functional.logsigmoid(z) + (1 - pt) * torch.nn.functional.logsigmoid(-z))).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return float(th.item())

    def summarize(theta):
        q = pi(theta)
        return {"theta": theta, "pi": q.round(4).tolist(), "argmax_response": int(np.argmax(q)), "expected_rstar": float(q @ rstar), "pi_best_response": float(q[1])}

    found = None
    for n01 in (1.0, 0.5, 0.2, 0.1):
        for n12 in (1.0, 0.5, 0.2, 0.1):
            n = np.array([n01, 10.0, n12])
            th = dpo_theta(n)
            s = summarize(th)
            if s["argmax_response"] == 0 and s["expected_rstar"] < 1.0:
                found = (n, s)
                break
        if found:
            break
    n, dpo = found
    # AuxDPO exact: implicit reward beta*theta*a + delta, delta in null(A) with A = grad log pi0 = a - pi0.a = a (pi0 uniform)
    # => delta in span{[1,1,0],[0,0,1]} (+ constants).  Fit theta and delta jointly.
    th = torch.zeros(1, requires_grad=True)
    c = torch.zeros(2, requires_grad=True)
    basis = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    opt = torch.optim.LBFGS([th, c], max_iter=2000, tolerance_grad=1e-12, tolerance_change=1e-15)
    pt, nt, at = torch.tensor(p), torch.tensor(n), torch.tensor(a)

    def closure():
        opt.zero_grad()
        r = beta * th * at + c @ basis
        z = torch.stack([r[i] - r[j] for i, j in pairs])
        loss = -(nt * (pt * torch.nn.functional.logsigmoid(z) + (1 - pt) * torch.nn.functional.logsigmoid(-z))).sum()
        loss.backward()
        return loss

    opt.step(closure)
    aux = summarize(float(th.item()))
    return {"beta": beta, "rstar": rstar.tolist(), "pair_counts": n.tolist(), "reference": summarize(0.0), "dpo": dpo, "auxdpo_exact": aux,
            "auxdpo_theta_predicted": (rstar[0] - rstar[1]) / (2 * beta)}


# --------------------------------------------------------------------------- T6
def t6_h3(seed: int = 0) -> Dict:
    w = make_world(P=600, rho_rf=0.0, rho_rl=0.3, seed=seed)
    out = {}
    p_ws = label_probs(w, _annot())
    p_mx = label_probs(w, _annot(m=0.5, axis_weight=2.0))

    def run(kind, feats, p, aux):
        pol = Policy(w, kind, feats, seed=seed)
        fit(pol, p, BETA, steps=2000, lr=0.05, aux=aux)
        return policy_metrics(pol, w, BETA, S)["win_rate"]

    full_ws = run("tabular", None, p_ws, False)

    def oracle(feats):
        """Best policy *inside* the class: argmax E[r_1] - beta KL(pi || pi_ref) (the objective DPO stands in for)."""
        pol = Policy(w, "linear", feats, seed=seed)
        opt = torch.optim.Adam(pol.parameters(), lr=0.05)
        r1 = torch.tensor(S * w.rz)
        for _ in range(2000):
            lp, l0 = pol.logp(), pol.ref_logp()
            pi = lp.exp()
            obj = (pi * r1).sum(1).mean() - BETA * (pi * (lp - l0)).sum(1).mean()
            opt.zero_grad()
            (-obj).backward()
            opt.step()
        return policy_metrics(pol, w, BETA, S)["win_rate"]

    # policy-class cell: features that cannot express r* (length correlates with r* at 0.3, so the policy can partially follow it).
    # Two denominators: the pre-registered gap to full capacity, and the gap to the best policy the class can represent
    # (the only part of the gap any training objective can close).
    for name, restricted in (("len_f_noise", ["len", "f", "noise"]), ("len_noise", ["noise", "len"])):
        r_dpo = run("linear", restricted, p_ws, False)
        r_aux = run("linear", restricted, p_ws, True)
        r_orc = oracle(restricted)
        out[f"policy_class_cell[{name}]"] = {"win_full": full_ws, "win_restricted_oracle": r_orc, "win_restricted_dpo": r_dpo, "win_restricted_auxdpo": r_aux,
                                             "recovery_of_gap_to_full": (r_aux - r_dpo) / (full_ws - r_dpo) if full_ws - r_dpo > 1e-9 else float("nan"),
                                             "recovery_of_gap_to_class_oracle": (r_aux - r_dpo) / (r_orc - r_dpo) if abs(r_orc - r_dpo) > 1e-9 else float("nan"),
                                             "share_of_gap_that_is_expressivity": (full_ws - r_orc) / (full_ws - r_dpo) if full_ws - r_dpo > 1e-9 else float("nan")}
    m_dpo = run("tabular", None, p_mx, False)
    m_aux = run("tabular", None, p_mx, True)
    out["mixture_cell_tabular"] = {"win_full_ws": full_ws, "win_mixture_dpo": m_dpo, "win_mixture_auxdpo": m_aux,
                                   "recovery": (m_aux - m_dpo) / (full_ws - m_dpo) if full_ws - m_dpo > 1e-9 else float("nan")}
    lf = ["rstar", "f", "len"]
    lw = run("linear", lf, p_ws, False)
    lm, la = run("linear", lf, p_mx, False), run("linear", lf, p_mx, True)
    out["mixture_cell_linear_full"] = {"win_ws": lw, "win_mixture_dpo": lm, "win_mixture_auxdpo": la, "recovery": (la - lm) / (lw - lm) if lw - lm > 1e-9 else float("nan")}
    return out


# --------------------------------------------------------------------------- T7
def t7_power(n_prompts: int = 300, n_seeds: int = 3, n_sim: int = 4000, seed: int = 0) -> Dict:
    """Sampling SD of the pre-registered statistics when only prompt and seed noise exist.

    Win indicators per prompt are Bernoulli with a prompt effect (sd 1.0 on the logit, shared across cells) and a
    seed effect (sd ``seed_sd`` on the logit).  True win-rates: full 0.65, broken 0.55, fixed recovers 0% (mixture)
    or 60% (policy class)."""
    rng = np.random.default_rng(seed)
    out = {}
    for seed_sd in (0.0, 0.1, 0.2):
        rec_mx, n_pc_pass = [], []
        for _ in range(n_sim // 10):
            pe = rng.normal(0, 1.0, n_prompts)  # prompt difficulty, shared by every cell (same eval prompts)

            def cell(wr, n=n_seeds):
                base = np.log(wr / (1 - wr))
                return np.stack([(rng.random(n_prompts) < 1 / (1 + np.exp(-(base + pe + rng.normal(0, seed_sd))))).mean() for _ in range(n)])

            full, broken = cell(0.65).mean(), cell(0.55)
            fixed_mx, fixed_pc = cell(0.55), cell(0.61)
            rec_mx.append((fixed_mx.mean() - broken.mean()) / (full - broken.mean()))
            per_seed = (fixed_pc - broken) / np.where(full - broken > 1e-9, full - broken, np.nan)
            n_pc_pass.append(int(np.sum(per_seed >= 0.5)))
        rec_mx = np.array(rec_mx)
        out[f"seed_logit_sd={seed_sd}"] = {"mixture_recovery_sd_when_true_0": float(np.nanstd(rec_mx)),
                                           "P(mixture recovery estimate >= 0.2 | true 0)": float(np.nanmean(rec_mx >= 0.2)),
                                           "P(>= 2 of 3 seeds recover >= 0.5 | true 0.6)": float(np.mean(np.array(n_pc_pass) >= 2))}
    return out


def run_all(out_dir: str = os.path.join("results", "tabular")) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    for name, fn in (("T1_gradient_identity", t1_gradient_identity), ("T5_prop3", t5_prop3), ("T2_h1", t2_h1), ("T3_h2", t3_h2),
                     ("T6_h3", t6_h3), ("T4_finite_sample_twin", t4_finite_sample_twin), ("T7_power", t7_power)):
        print(f"== {name}", flush=True)
        report[name] = fn()
        with open(os.path.join(out_dir, "tabular_report.json"), "w") as f:
            json.dump(report, f, indent=2, default=float)
    try:
        from .figures import draw

        draw(report, out_dir)
    except Exception as e:  # figures are a convenience; the JSON is the record
        print("figures skipped:", e)
    print("wrote", out_dir)
    return report
