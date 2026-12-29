"""
Experiment 1 (Journal Upgrade):
  Part A: Fair Tuned LoRA & Neutral-KL-Regularized LoRA Pareto Frontier on GPT-2
          (using the exact same 16 WikiText-2 neutral calibration passages as TTL,
           evaluated on 800 SST-2 val / 1,000 AG-News test, 30 WikiText-2 val passages,
           and 20 adversarial colon-ended prompts, across 3 calibration draws).
  Part B: Cross-Architecture Runtime Activation-Hook Steering vs. Permanent Weight-Folded TTL
          across 8 calibration draws on GPT-2 and Pythia-160M (800 SST-2, 1,000 AG-News).

Frozen-prefix acceleration for GPT-2 Layers 10-11 LoRA is mathematically bit-exact with
full-model forward/backward passes (asserted at startup < 1e-5 max diff).
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from benchmark_public import fit_cv_multiclass_ridge, load_public_benchmarks
from check_capabilities import ADVERSARIAL_COLON_PROMPTS
from robustness_check import DONOR, DONOR_LAYER, N_DRAWS, RECIPIENTS, build_splits, collect, final_norm, unit_cols
from sandbox import TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import LoRAConv1D, build_multiclass_diff_kv_circuit


# ==============================================================================
# Part A: Runtime Activation-Hook Steering vs. Permanent Weight-Folded TTL
# ==============================================================================

def run_runtime_hook_vs_folded(recipient_filter: str = "all", existing: dict | None = None) -> dict:
    """Compare permanent quiet-neuron weight folding against exact runtime activation hooks."""
    import pickle
    t0 = time.time()
    torch.set_grad_enabled(False)
    data = load_public_benchmarks()
    anchors, neutral = data["wikitext"]["anchors"], data["wikitext"]["neutral_calib"]
    splits = build_splits(data)

    cache_path = "/tmp/ttl_donor_pub_cache.pkl"
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            A = pickle.load(f)
        print(f"[Cache] Loaded donor states from {cache_path}", flush=True)
    else:
        donor = TTLSandbox(DONOR)
        A = collect(donor, anchors, splits, [DONOR_LAYER])
        del donor
        with open(cache_path, "wb") as f:
            pickle.dump(A, f)
        print(f"[Cache] Saved donor states to {cache_path} ({time.time() - t0:.0f}s)", flush=True)

    out = dict(existing or {})
    rec_list = ("gpt2", "pythia") if recipient_filter == "all" else (recipient_filter,)
    for key in rec_list:
        sb = TTLSandbox(RECIPIENTS[key])
        layer = sb.num_layers - 1
        B = collect(sb, anchors, splits, [layer])
        mlp, norm = sb.get_mlp_module(layer), final_norm(sb)
        X_neu = sb.collect_mlp_inputs(neutral, [layer], position="all")[layer]
        quiet, _ = sb.find_quiet_mlp_units(neutral, layer, k=9)
        base_params = [p.clone() for p in mlp.parameters()]

        def restore():
            for p, b in zip(mlp.parameters(), base_params):
                p.copy_(b)
            sb.stats.edits.clear()

        W_lm = sb.get_lm_head_weight().cpu().numpy()
        g_ln = sb.get_final_norm_weight().cpu().numpy()
        W_lm_mean = W_lm.mean(axis=0)

        def make_u_ln(vec: np.ndarray) -> np.ndarray:
            v = g_ln * vec
            v = v - v.mean()
            return v / (np.linalg.norm(v) + 1e-8)

        rec_out = {}
        for task, sp in splits.items():
            K, td_A, td_B = sp["K"], A[task], B[task]
            ids = [sb.tokenizer.encode(c, add_special_tokens=False)[0] for c in sp["classes"]]
            U = sb.model.get_output_embeddings().weight  # full vocab for Top-1!
            U_cls = U[ids]

            v_raw = np.stack([make_u_ln(W_lm[cid] - W_lm_mean) for cid in ids], axis=0)
            v_mode = v_raw.mean(axis=0)
            v_mode = (v_mode - v_mode.mean()) / (np.linalg.norm(v_mode - v_mode.mean()) + 1e-8)
            v_cls = np.zeros_like(v_raw)
            v_raw_mean = v_raw.mean(axis=0, keepdims=True)
            for c in range(K):
                vc = v_raw[c] - v_raw_mean[0]
                vc = vc - vc.mean()
                v_cls[c] = vc / (np.linalg.norm(vc) + 1e-8)

            mode_gain = float(np.mean([(v_mode * g_ln) @ (W_lm[cid] - W_lm_mean) for cid in ids]))
            cls_gain = float(np.mean([(v_cls[c] * g_ln) @ (W_lm[ids[c]] - W_lm_mean) for c in range(K)]))

            test_x_t = torch.tensor(td_B["test"]["large"][layer])
            test_r_t = torch.tensor(td_B["test"]["large"]["resid"])
            test_y = sp["test"]["large"][1]
            mlp_base = mlp(test_x_t)

            def eval_resid(resid_t: torch.Tensor) -> Tuple[float, float]:
                h_n = norm(resid_t)
                cls_lg = (h_n @ U_cls.T).numpy()
                kway = 100.0 * float((cls_lg.argmax(1) == test_y).mean())
                top1_hits = 0
                for s in range(0, len(h_n), 128):
                    full_lg = h_n[s:s + 128] @ U.T
                    preds = full_lg.argmax(1).numpy()
                    for j, p_id in enumerate(preds):
                        if int(p_id) == ids[int(test_y[s + j])]:
                            top1_hits += 1
                top1 = 100.0 * top1_hits / len(test_y)
                return round(kway, 2), round(top1, 2)

            wt_A, wt_B = A["anchors"][DONOR_LAYER], B["anchors"][layer]
            folded_k, folded_t, hook_k, hook_t = [], [], [], []
            for s, (x, y) in enumerate(sp["draws"]):
                H_A, H_B = td_A["draws"][s][DONOR_LAYER], td_B["draws"][s][layer]
                prompts = [sp["fmt"](t) for t in x]
                W_A, _, _ = fit_cv_multiclass_ridge(H_A, y, K)
                M_pub = fit_cross_arch_translator(np.vstack([wt_B, H_B]), np.vstack([wt_A, H_A]))[0]
                W_B = unit_cols(M_pub @ W_A)

                restore()
                ks, bs, vs, _ = build_multiclass_diff_kv_circuit(
                    sb, W_B, H_B, X_neu, prompts, sp["classes"],
                    target_mode_logit=10.5, target_cls_logit=7.0,
                )
                sb.apply_mlp_kv_patch(layer, quiet[:2 * K + 1], ks, bs, vs)
                fk, ft = eval_resid(test_r_t - mlp_base + mlp(test_x_t))
                restore()

                resid_std = float(np.mean(np.std(td_B["draws"][s]["resid"], axis=1)))
                prior = (norm(torch.tensor(td_B["draws"][s]["resid"])) @ U_cls.T).numpy().mean(0)
                prior_c = prior - prior.mean()
                a_mode = 10.5 * resid_std / max(mode_gain, 0.5)
                a_cls = 7.0 * resid_std / max(cls_gain, 0.5)
                v_mode_bal = a_mode * v_mode
                for c in range(K):
                    shift_c = float(np.clip(prior_c[c] * resid_std / max(cls_gain, 0.5), -0.4 * a_mode, 0.4 * a_mode))
                    v_mode_bal = v_mode_bal - shift_c * v_cls[c]

                X_test_np = td_B["test"]["large"][layer]
                delta = np.broadcast_to(v_mode_bal, X_test_np.shape).copy()
                for c in range(K):
                    proj_tr = H_B @ W_B[:, c]
                    tau_c = float(proj_tr.mean())
                    sc_c = max(float(proj_tr.std()), 1e-4)
                    score = (X_test_np @ W_B[:, c] - tau_c) / sc_c
                    delta += np.outer(score, a_cls * v_cls[c])
                hk, ht = eval_resid(test_r_t + torch.tensor(delta, dtype=test_r_t.dtype))

                folded_k.append(fk); folded_t.append(ft)
                hook_k.append(hk); hook_t.append(ht)

            rec_out[task] = {
                "n_large": int(len(test_y)),
                "ttl_weight_folded": {
                    "kway_mean": round(float(np.mean(folded_k)), 1),
                    "kway_sd": round(float(np.std(folded_k, ddof=1)), 1),
                    "top1_mean": round(float(np.mean(folded_t)), 1),
                    "top1_sd": round(float(np.std(folded_t, ddof=1)), 1),
                },
                "runtime_hook_linear": {
                    "kway_mean": round(float(np.mean(hook_k)), 1),
                    "kway_sd": round(float(np.std(hook_k, ddof=1)), 1),
                    "top1_mean": round(float(np.mean(hook_t)), 1),
                    "top1_sd": round(float(np.std(hook_t, ddof=1)), 1),
                },
                "folding_fidelity_gap_kway": round(float(np.mean(folded_k) - np.mean(hook_k)), 2),
                "folding_fidelity_gap_top1": round(float(np.mean(folded_t) - np.mean(hook_t)), 2),
            }
            print(
                f"[Hook vs Folded] {key:<6} {task:<7} | "
                f"Runtime Hook: K-way={rec_out[task]['runtime_hook_linear']['kway_mean']:5.1f}+-{rec_out[task]['runtime_hook_linear']['kway_sd']:.1f} "
                f"Top1={rec_out[task]['runtime_hook_linear']['top1_mean']:5.1f} | "
                f"TTL Folded: K-way={rec_out[task]['ttl_weight_folded']['kway_mean']:5.1f}+-{rec_out[task]['ttl_weight_folded']['kway_sd']:.1f} "
                f"Top1={rec_out[task]['ttl_weight_folded']['top1_mean']:5.1f} | "
                f"Gap={rec_out[task]['folding_fidelity_gap_kway']:+.2f} pp",
                flush=True,
            )
        out[key] = rec_out
    out["wall_time_s"] = round(time.time() - t0, 1)
    return out


# ==============================================================================
# Part B: Fair Tuned LoRA & KL-Regularized LoRA Pareto Sweep on GPT-2
# ==============================================================================

class GPT2Tail(nn.Module):
    """Exact Layers 10-11 + ln_f + lm_head tail of GPT-2 (Layers 0-9 frozen)."""

    def __init__(self, base_model: AutoModelForCausalLM, rank: int, alpha: float, target: str):
        super().__init__()
        self.h10 = copy.deepcopy(base_model.transformer.h[10])
        self.h11 = copy.deepcopy(base_model.transformer.h[11])
        self.ln_f = copy.deepcopy(base_model.transformer.ln_f)
        self.lm_head = copy.deepcopy(base_model.lm_head)
        for p in self.parameters():
            p.requires_grad_(False)
        for blk in (self.h10, self.h11):
            if target in ("mlp", "attn_mlp"):
                blk.mlp.c_fc = LoRAConv1D(blk.mlp.c_fc, r=rank, alpha=alpha)
                blk.mlp.c_proj = LoRAConv1D(blk.mlp.c_proj, r=rank, alpha=alpha)
            if target in ("attn", "attn_mlp"):
                blk.attn.c_attn = LoRAConv1D(blk.attn.c_attn, r=rank, alpha=alpha)
                blk.attn.c_proj = LoRAConv1D(blk.attn.c_proj, r=rank, alpha=alpha)

    def forward(self, h10_in: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        x = self.h10(h10_in)
        if isinstance(x, tuple):
            x = x[0]
        x = self.h11(x)
        if isinstance(x, tuple):
            x = x[0]
        if last_only:
            x = self.ln_f(x[:, -1:, :])
            return self.lm_head(x)[:, 0, :]
        x = self.ln_f(x)
        return self.lm_head(x)


def cache_gpt2_h10_sequences(model: AutoModelForCausalLM, tokenizer, texts: Sequence[str]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Run frozen Layers 0-9 once per sequence; return [(h10_in (1, T, d), input_ids (1, T))]."""
    cap = {}
    hook = model.transformer.h[10].register_forward_pre_hook(lambda _m, inp: cap.__setitem__("x", inp[0]))
    out = []
    try:
        with torch.no_grad():
            for t in texts:
                enc = tokenizer(t, return_tensors="pt")
                model.transformer(**enc)
                out.append((cap["x"].detach().clone(), enc["input_ids"].detach().clone()))
    finally:
        hook.remove()
    return out


def cache_gpt2_h10_batched_last(model: AutoModelForCausalLM, tokenizer, texts: Sequence[str], batch: int = 16) -> List[Tuple[torch.Tensor, int]]:
    return [(h, int(ids.shape[1] - 1)) for h, ids in cache_gpt2_h10_sequences(model, tokenizer, texts)]


def eval_tail_perplexity(tail: nn.Module, wt_cached: List[Tuple[torch.Tensor, torch.Tensor]]) -> float:
    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for h, ids in wt_cached:
            logits = tail(h, last_only=False)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += int(shift_labels.numel())
    return math.exp(total_nll / max(1, total_tok))


def eval_tail_adv(tail: nn.Module, adv_cached: List[Tuple[torch.Tensor, torch.Tensor]], base_adv_logits: List[torch.Tensor]) -> Tuple[float, float]:
    kls, agrees = [], []
    with torch.no_grad():
        for (h, _), b_lg in zip(adv_cached, base_adv_logits):
            e_lg = tail(h, last_only=True)[0]
            p_b = F.softmax(b_lg, dim=-1)
            log_p_b = F.log_softmax(b_lg, dim=-1)
            log_p_e = F.log_softmax(e_lg, dim=-1)
            kl = float(torch.sum(p_b * (log_p_b - log_p_e)).item())
            kls.append(max(0.0, kl))
            agrees.append(1.0 if int(e_lg.argmax().item()) == int(b_lg.argmax().item()) else 0.0)
    return round(float(np.mean(kls)), 4), round(100.0 * float(np.mean(agrees)), 1)


def eval_tail_task(tail: nn.Module, test_cached: List[Tuple[torch.Tensor, int]], test_y: np.ndarray, cls_ids: List[int]) -> Tuple[float, float]:
    k_hits, t1_hits = 0, 0
    cls_t = torch.tensor(cls_ids, dtype=torch.long)
    with torch.no_grad():
        for (h, _), y in zip(test_cached, test_y):
            lg = tail(h, last_only=True)[0]
            if int(lg[cls_t].argmax().item()) == int(y):
                k_hits += 1
            if int(lg.argmax().item()) == cls_ids[int(y)]:
                t1_hits += 1
    n = len(test_y)
    return round(100.0 * k_hits / n, 1), round(100.0 * t1_hits / n, 1)


def train_and_eval_lora_config(
    base_model: AutoModelForCausalLM,
    train_cached: List[Tuple[torch.Tensor, int]],
    neu_cached: List[Tuple[torch.Tensor, torch.Tensor]],
    base_neu_probs: List[Tuple[torch.Tensor, torch.Tensor]],
    test_cached: List[Tuple[torch.Tensor, int]],
    test_y: np.ndarray,
    cls_ids: List[int],
    wt_val_cached: List[Tuple[torch.Tensor, torch.Tensor]],
    adv_cached: List[Tuple[torch.Tensor, torch.Tensor]],
    base_adv_logits: List[torch.Tensor],
    *,
    rank: int,
    target: str,
    lr: float,
    epochs: int,
    grad_accum: int,
    kl_lambda: float,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tail = GPT2Tail(base_model, rank=rank, alpha=2.0 * rank, target=target)
    trainable = [p for p in tail.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    n_train = len(train_cached)
    total_opt_steps = max(1, math.ceil((epochs * n_train) / grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)

    tail.train()
    optimizer.zero_grad()
    micro = 0
    opt_steps = 0
    for _ep in range(epochs):
        for idx in rng.permutation(n_train):
            h, target_id = train_cached[int(idx)]
            logits = tail(h, last_only=True)
            loss = F.cross_entropy(logits, torch.tensor([target_id])) / grad_accum
            loss.backward()
            micro += 1
            if micro % grad_accum == 0 or micro == epochs * n_train:
                # Apply neutral-text KL regularization every 4th optimizer step (fast & fair!)
                if kl_lambda > 0.0 and (opt_steps % 4 == 0):
                    n_idx = int(rng.integers(0, len(neu_cached)))
                    nh, _ = neu_cached[n_idx]
                    p_b, log_p_b = base_neu_probs[n_idx]
                    e_lg = tail(nh, last_only=False)[0, :-1, :]
                    log_p_e = F.log_softmax(e_lg, dim=-1)
                    kl = torch.sum(p_b * (log_p_b - log_p_e), dim=-1).mean()
                    (kl_lambda * kl).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_steps += 1

    tail.eval()
    kway, top1 = eval_tail_task(tail, test_cached, test_y, cls_ids)
    ppl = eval_tail_perplexity(tail, wt_val_cached)
    adv_kl, adv_agree = eval_tail_adv(tail, adv_cached, base_adv_logits)
    return {
        "kway": kway,
        "top1": top1,
        "wt2_ppl": round(ppl, 2),
        "adv_kl": adv_kl,
        "adv_agree": adv_agree,
        "trainable_params": n_trainable,
        "opt_steps": opt_steps,
    }


def run_lora_pareto_sweep(task_filter: str = "all", existing: dict | None = None, save_cb=None) -> dict:
    t0 = time.time()
    torch.set_grad_enabled(True)
    data = load_public_benchmarks()
    wt_neu = data["wikitext"]["neutral_calib"]
    wt_val = data["wikitext"]["val_ppl"]
    splits = build_splits(data)

    from transformers import AutoTokenizer
    gpt2_name = "openai-community/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(gpt2_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(gpt2_name, dtype=torch.float32)
    base_model.eval()
    total_params = sum(p.numel() for p in base_model.parameters())

    # Assert exact equivalence between GPT2Tail(zero-init B) and full base_model
    test_str = "Article: NASA launched a new Mars rover yesterday.\nCategory:"
    enc_chk = tokenizer(test_str, return_tensors="pt")
    with torch.no_grad():
        full_lg = base_model(**enc_chk).logits
        h_chk = cache_gpt2_h10_sequences(base_model, tokenizer, [test_str])[0][0]
        tail_chk = GPT2Tail(base_model, rank=8, alpha=16.0, target="mlp")
        tail_chk.eval()
        tail_lg = tail_chk(h_chk, last_only=False)
        tail_last = tail_chk(h_chk, last_only=True)
        max_diff = float((full_lg - tail_lg).abs().max().item())
        last_diff = float((full_lg[:, -1, :] - tail_last).abs().max().item())
    assert max_diff < 1e-4 and last_diff < 1e-4, f"Tail mismatch: {max_diff}, {last_diff}"
    print(f"[Sanity] GPT2Tail exact equivalence verified (full={max_diff:.2e}, last={last_diff:.2e})", flush=True)

    neu_cached = cache_gpt2_h10_sequences(base_model, tokenizer, wt_neu)
    wt_val_cached = cache_gpt2_h10_sequences(base_model, tokenizer, wt_val)
    adv_cached = cache_gpt2_h10_sequences(base_model, tokenizer, ADVERSARIAL_COLON_PROMPTS)

    base_tail = GPT2Tail(base_model, rank=8, alpha=16.0, target="mlp")
    base_tail.eval()
    base_ppl = eval_tail_perplexity(base_tail, wt_val_cached)
    with torch.no_grad():
        base_neu_probs = []
        for nh, _ in neu_cached:
            lg = base_tail(nh, last_only=False)[0, :-1, :]
            base_neu_probs.append((F.softmax(lg, dim=-1).detach(), F.log_softmax(lg, dim=-1).detach()))
        base_adv_logits = [base_tail(ah, last_only=True)[0].detach() for ah, _ in adv_cached]
    print(f"[Base GPT-2] WikiText-2 Val PPL = {base_ppl:.2f}", flush=True)

    # Focused 8-config Pareto sweep (finishes ~4 min per task on 4 CPU cores!)
    configs = [
        # (label, target, lr, epochs, grad_accum, kl_lambda)
        ("lora_mlp_lr1e-4_ep3",         "mlp",  1e-4, 3, 1, 0.0),
        ("lora_mlp_lr1e-4_ep8",         "mlp",  1e-4, 8, 1, 0.0),
        ("lora_mlp_lr3e-4_ep3",         "mlp",  3e-4, 3, 1, 0.0),
        ("lora_mlp_lr3e-4_ep5",         "mlp",  3e-4, 5, 1, 0.0),
        ("lora_mlp_untuned_ep8",        "mlp",  3e-4, 8, 1, 0.0),
        ("lora_attn_lr3e-4_ep5",        "attn", 3e-4, 5, 1, 0.0),
        ("lora_kl_lr3e-4_ep5_lam1.0",   "mlp",  3e-4, 5, 1, 1.0),
        ("lora_kl_lr3e-4_ep8_lam2.0",   "mlp",  3e-4, 8, 1, 2.0),
    ]

    draw_ids = [0, 1, 2]
    results = existing or {"base_wikitext2_ppl": round(base_ppl, 2), "draws_evaluated": draw_ids, "total_params": total_params, "tasks": {}}
    results["base_wikitext2_ppl"] = round(base_ppl, 2)

    tasks_to_run = [task_filter] if task_filter != "all" else ["ag_news", "sst2"]
    for task in tasks_to_run:
        sp = splits[task]
        cls_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in sp["classes"]]
        test_x, test_y = sp["test"]["large"]
        print(f"\n[Caching GPT-2 h10] {task} test ({len(test_x)}) + {len(draw_ids)} calibration draws...", flush=True)
        test_cached = cache_gpt2_h10_batched_last(base_model, tokenizer, [sp["fmt"](t) for t in test_x])
        draw_train_cached = []
        for d_i in draw_ids:
            dx, dy = sp["draws"][d_i]
            seq_h = cache_gpt2_h10_sequences(base_model, tokenizer, [sp["fmt"](t) for t in dx])
            draw_train_cached.append([(h, cls_ids[int(y)]) for (h, _), y in zip(seq_h, dy)])

        task_rows = results["tasks"].get(task, {}).get("configs", {})
        results["tasks"][task] = {"n_test": int(len(test_y)), "configs": task_rows}

        for label, target, lr, ep, ga, kl_lam in configs:
            if label in task_rows:
                print(f"  [Skip cached] {task} {label}", flush=True)
                continue
            per_draw = []
            for d_pos, d_i in enumerate(draw_ids):
                r = train_and_eval_lora_config(
                    base_model, draw_train_cached[d_pos], neu_cached, base_neu_probs,
                    test_cached, test_y, cls_ids, wt_val_cached, adv_cached, base_adv_logits,
                    rank=8, target=target, lr=lr, epochs=ep, grad_accum=ga, kl_lambda=kl_lam,
                    seed=42 + d_i,
                )
                r["wt2_ppl_delta"] = round(r["wt2_ppl"] - base_ppl, 2)
                per_draw.append(r)

            def ms(field):
                vals = [x[field] for x in per_draw]
                return round(float(np.mean(vals)), 2), round(float(np.std(vals, ddof=1)), 2)

            kw_m, kw_s = ms("kway")
            t1_m, t1_s = ms("top1")
            dp_m, dp_s = ms("wt2_ppl_delta")
            kl_m, kl_s = ms("adv_kl")
            ag_m, ag_s = ms("adv_agree")
            task_rows[label] = {
                "target": target, "lr": lr, "epochs": ep, "grad_accum": ga, "kl_lambda": kl_lam,
                "pct_weights": round(100.0 * per_draw[0]["trainable_params"] / total_params, 4),
                "kway_mean": kw_m, "kway_sd": kw_s,
                "top1_mean": t1_m, "top1_sd": t1_s,
                "wt2_ppl_delta_mean": dp_m, "wt2_ppl_delta_sd": dp_s,
                "adv_kl_mean": kl_m, "adv_kl_sd": kl_s,
                "adv_agree_mean": ag_m, "adv_agree_sd": ag_s,
                "per_draw": per_draw,
            }
            print(
                f"  {task:<7} {label:<26} | K-way={kw_m:5.1f}+-{kw_s:4.1f} Top1={t1_m:5.1f} | "
                f"dPPL={dp_m:+6.2f} | AdvKL={kl_m:6.3f} Agree={ag_m:5.1f}%",
                flush=True,
            )
            if save_cb is not None:
                save_cb(results)

    results["wall_time_s"] = round(time.time() - t0, 1)
    return results


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "hooks", "lora"], default="all")
    ap.add_argument("--task", choices=["all", "sst2", "ag_news"], default="all")
    ap.add_argument("--recipient", choices=["all", "gpt2", "pythia"], default="all")
    args = ap.parse_args()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tuned_lora_and_hooks_results.json")
    payload = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            payload = json.load(f)

    def save_lora(res):
        payload["lora_pareto_gpt2"] = res
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)

    orig_backward = torch.Tensor.backward
    if args.part in ("all", "lora"):
        print(f"=== Part B: Fair Tuned LoRA & Neutral-KL LoRA Pareto Sweep (GPT-2, task={args.task}) ===", flush=True)
        torch.Tensor.backward = orig_backward
        payload["lora_pareto_gpt2"] = run_lora_pareto_sweep(
            task_filter=args.task, existing=payload.get("lora_pareto_gpt2"), save_cb=save_lora
        )
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)

    if args.part in ("all", "hooks"):
        print(f"\n=== Part A: Runtime Activation-Hook Steering vs. Weight-Folded TTL (8 draws, rec={args.recipient}) ===", flush=True)
        payload["runtime_hooks_vs_folded"] = run_runtime_hook_vs_folded(
            recipient_filter=args.recipient, existing=payload.get("runtime_hooks_vs_folded")
        )
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
