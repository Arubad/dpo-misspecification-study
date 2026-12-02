"""Sample K responses per prompt from the reference policy (batched, seeded).

Decoding is fully explicit.  Qwen2.5-Instruct ships a ``generation_config``
with ``repetition_penalty=1.1``, ``top_k=20``, ``temperature=0.7`` and
``top_p=0.8``; ``generate`` silently applies any of these we do not override.
That would (a) make the training responses come from a truncated, penalised
distribution rather than pi_ref, (b) put a repetition penalty on the "greedy"
evaluation answers, which interacts with the length behaviour H1 measures, and
(c) bias the KL estimate, which needs samples from pi itself.  ``decoding_config``
returns exactly what is passed, and callers record it.
"""
from __future__ import annotations

from typing import Dict, List

import torch
from tqdm.auto import tqdm

from .prompts import chat_format


def load_causal_lm(name: str, dtype, device, lora_adapter: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    if lora_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_adapter)
        model = model.merge_and_unload()
    model.to(device).eval()
    return tok, model


def stop_token_ids(model, tokenizer) -> List[int]:
    ids = set()
    g = getattr(model, "generation_config", None)
    e = getattr(g, "eos_token_id", None) if g is not None else None
    if isinstance(e, int):
        ids.add(e)
    elif e:
        ids.update(int(x) for x in e)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return sorted(ids)


def decoding_config(greedy: bool, temperature: float, top_p: float, max_new_tokens: int, k: int = 1) -> Dict:
    """The complete set of decoding arguments; overrides every model default that changes the distribution."""
    cfg = dict(max_new_tokens=int(max_new_tokens), repetition_penalty=1.0, no_repeat_ngram_size=0, num_return_sequences=1 if greedy else int(k))
    if greedy:
        cfg.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    else:
        cfg.update(do_sample=True, temperature=float(temperature), top_p=float(top_p), top_k=0)
    return cfg


@torch.no_grad()
def sample_responses(
    model,
    tokenizer,
    prompts: List[str],
    k: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    batch_size: int,
    seed: int,
    system: str | None = None,
    greedy: bool = False,
) -> List[Dict]:
    """Return a list of ``{"prompt_idx", "sample_idx", "prompt_text", "response", "n_tokens", "finished"}``.

    ``n_tokens`` counts generated tokens up to and including the stop token.
    ``finished`` is True when the model emitted a stop token, False when it was
    cut off at ``max_new_tokens``.  A cut-off response must not be trained as
    "this text, then stop" (see ``train/dataset.py``).
    """
    device = next(model.parameters()).device
    stops = torch.tensor(stop_token_ids(model, tokenizer), device=device)
    kwargs = decoding_config(greedy, temperature, top_p, max_new_tokens, k)
    kwargs["pad_token_id"] = tokenizer.pad_token_id
    kwargs["eos_token_id"] = stops.tolist()
    reps = kwargs["num_return_sequences"]
    out: List[Dict] = []
    formatted = [chat_format(tokenizer, p, system) for p in prompts]
    for start in tqdm(range(0, len(formatted), batch_size), desc="sampling"):
        chunk = formatted[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
        torch.manual_seed(seed + start)  # generation uses the global RNG
        ids = model.generate(**enc, **kwargs)
        new = ids[:, enc["input_ids"].shape[1] :]
        is_stop = torch.isin(new, stops)
        has_stop = is_stop.any(dim=1)
        # position of the first stop token; length = tokens up to and including it
        first = torch.where(has_stop, is_stop.float().argmax(dim=1), torch.full_like(has_stop, new.shape[1], dtype=torch.long))
        n_tok = torch.where(has_stop, first + 1, torch.full_like(first, new.shape[1]))
        texts = tokenizer.batch_decode(new, skip_special_tokens=True)
        for j, text in enumerate(texts):
            p_local = j // reps
            out.append(
                {
                    "prompt_idx": start + p_local,
                    "sample_idx": j % reps,
                    "prompt_text": prompts[start + p_local],
                    "response": text.strip(),
                    "n_tokens": int(n_tok[j].item()),
                    "finished": bool(has_stop[j].item()),
                }
            )
    return out
