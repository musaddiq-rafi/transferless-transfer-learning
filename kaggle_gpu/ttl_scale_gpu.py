"""
Headless Kaggle GPU Scaling Suite — Transferless Transfer Learning (TTL) at 1.4B - 7.6B Scale.

Runs strictly gradient-free, zero-recipient-label cross-architecture weight compilation across:
  1. SmolLM2-1.7B-Instruct (Llama, 1.71B, d=2048) -> Qwen2.5-1.5B (Qwen2, 1.54B, d=1536, SwiGLU)
  2. Qwen2.5-1.5B (Qwen2, 1.54B, d=1536)          -> SmolLM2-1.7B (Llama, 1.71B, d=2048, SwiGLU)
  3. Qwen2.5-3B (Qwen2, 3.09B, d=2048, 36L)       -> SmolLM2-1.7B (Llama, 1.71B, d=2048, SwiGLU)
  4. Qwen2.5-1.5B (SwiGLU, RMSNorm, d=1536)       -> Pythia-1.4B (GPT-NeoX, GELU, LayerNorm, d=2048)
  5. Qwen2.5-7B (Qwen2, 7.62B, d=3584, 28L)       -> SmolLM2-1.7B (Llama, 1.71B, d=2048, SwiGLU)

Benchmarks:
  - AG-News    (K=4,  8 disjoint draws x 80 calib, 1,000 test) -> 5 SwiGLU or 9 GELU quiet units
  - DBPedia-14 (K=14, 5 disjoint draws x 210 calib, 700 test)  -> 15 SwiGLU or 29 GELU quiet units
  - WikiText-2 (30 official validation passages) for exact perplexity shift (dPPL)

All pairs report Base, Label-Bias Removed (no edit), Matched Random Control, TTL,
TTL Disjoint Prompts (zero label leakage), Same-Model Oracle, Donor Classifier Probe,
and Automatic Zero-Label Donor Layer Selection.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import re
import time
import traceback
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    else (torch.float16 if torch.cuda.is_available() else torch.float32)
)
OUT_JSON = "/kaggle/working/scale_1b_8b_results.json" if os.path.exists("/kaggle/working") else "scale_1b_8b_results.json"

print(f"=== TTL 1B-7B GPU Scaling Suite | Device={DEVICE} | Dtype={DTYPE} | GPUs={torch.cuda.device_count()} ===", flush=True)
if torch.cuda.is_available():
    for gi in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(gi)
        print(f"  GPU {gi}: {p.name} ({p.total_memory / 1e9:.1f} GB VRAM)", flush=True)


# ==============================================================================
# 1. Closed-Form Linear Algebra Utilities (ZERO Gradients)
# ==============================================================================

def clean_text(s: str, max_chars: int = 180) -> str:
    s = re.sub(r"\s+", " ", s.replace("\\", " ")).strip()
    return s[:max_chars].rsplit(" ", 1)[0].strip() if len(s) > max_chars else s


def stratified_sample(items, K: int, per_class: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    by_c: Dict[int, List[str]] = {c: [] for c in range(K)}
    for t, l in items:
        by_c[int(l)].append(t)
    xs, ys = [], []
    for c in range(K):
        for i in rng.choice(len(by_c[c]), size=per_class, replace=False):
            xs.append(by_c[c][int(i)])
            ys.append(c)
    return xs, np.array(ys, dtype=np.int64)


def unit_cols(W: np.ndarray) -> np.ndarray:
    return W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)


def fit_cv_multiclass_ridge(X: np.ndarray, y: np.ndarray, K: int, regs=(1.0, 5.0, 15.0, 50.0, 150.0)):
    N = X.shape[0]
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Y = np.zeros((N, K), dtype=np.float64)
    Y[np.arange(N), y] = 1.0
    Y -= Y.mean(axis=0, keepdims=True)
    idx = np.arange(N)
    best_reg, best_acc = regs[0], -1.0
    for reg in regs:
        hits = 0
        for f in range(5):
            va = (idx % 5) == f
            tr = ~va
            W_f = Xc[tr].T @ np.linalg.solve(Xc[tr] @ Xc[tr].T + reg * np.eye(int(tr.sum())), Y[tr])
            hits += int((np.argmax(Xc[va] @ W_f, axis=1) == y[va]).sum())
        acc = 100.0 * hits / N
        if acc > best_acc:
            best_acc, best_reg = acc, reg
    W = Xc.T @ np.linalg.solve(Xc @ Xc.T + best_reg * np.eye(N), Y)
    return unit_cols(W).astype(np.float32), best_reg, round(best_acc, 1)


def fit_cross_arch_translator(H_B: np.ndarray, H_A: np.ndarray, regs=(1.0, 5.0, 15.0, 50.0, 150.0, 500.0)):
    H_B, H_A = H_B.astype(np.float64), H_A.astype(np.float64)
    N = H_B.shape[0]
    B0 = H_B - H_B.mean(0, keepdims=True)
    A0 = H_A - H_A.mean(0, keepdims=True)
    sig_B = float(np.sqrt(np.mean(B0 ** 2)) + 1e-8)
    sig_A = float(np.sqrt(np.mean(A0 ** 2)) + 1e-8)
    Bn, An = B0 / sig_B, A0 / sig_A
    idx = np.arange(N)
    best_reg, best_r2 = regs[0], -1e9
    for reg in regs:
        preds = np.zeros_like(An)
        for f in range(5):
            va = (idx % 5) == f
            tr = ~va
            M_f = Bn[tr].T @ np.linalg.solve(Bn[tr] @ Bn[tr].T + reg * np.eye(int(tr.sum())), An[tr])
            preds[va] = Bn[va] @ M_f
        r2 = 1.0 - float(np.sum((An - preds) ** 2) / (np.sum(An ** 2) + 1e-8))
        if r2 > best_r2:
            best_r2, best_reg = r2, reg
    M = (sig_A / sig_B) * (Bn.T @ np.linalg.solve(Bn @ Bn.T + best_reg * np.eye(N), An))
    return M.astype(np.float32), best_reg, round(best_r2, 4)


def task_subspace_cos(H_B: np.ndarray, H_A: np.ndarray, W_A: np.ndarray, M: np.ndarray) -> float:
    ZA = H_A @ W_A
    ZA = ZA - ZA.mean(0, keepdims=True)
    ZB = H_B @ (M @ W_A)
    ZB = ZB - ZB.mean(0, keepdims=True)
    return float(np.mean([
        np.dot(ZA[:, c], ZB[:, c]) / (np.linalg.norm(ZA[:, c]) * np.linalg.norm(ZB[:, c]) + 1e-8)
        for c in range(W_A.shape[1])
    ]))


def ridge_discriminant(X_pos: np.ndarray, X_neg: np.ndarray, reg_frac: float = 0.05) -> np.ndarray:
    d = X_pos.shape[1]
    mu_p, mu_n = X_pos.mean(0), X_neg.mean(0)
    Cp = ((X_pos - mu_p).T @ (X_pos - mu_p)) / max(1, len(X_pos))
    Cn = ((X_neg - mu_n).T @ (X_neg - mu_n)) / max(1, len(X_neg))
    S = 0.5 * (Cp + Cn)
    lam = reg_frac * float(np.trace(S)) / d
    w = np.linalg.solve(S + lam * np.eye(d), mu_p - mu_n)
    return (w / (np.linalg.norm(w) + 1e-8)).astype(np.float32)


def fit_homogeneous_gate(X_pos: np.ndarray, X_neg: np.ndarray, neg_target: float = -2.5, reg_frac: float = 0.02) -> np.ndarray:
    d = X_pos.shape[1]
    A = (X_pos.T @ X_pos) / max(1, len(X_pos)) + (X_neg.T @ X_neg) / max(1, len(X_neg))
    lam = reg_frac * float(np.trace(A)) / d
    w = np.linalg.solve(A + lam * np.eye(d), X_pos.mean(0) + neg_target * X_neg.mean(0))
    return (w / (np.linalg.norm(w) + 1e-8)).astype(np.float32)


def fit_implicit_constant(X: np.ndarray, reg_frac: float = 0.05) -> np.ndarray:
    d = X.shape[1]
    A = (X.T @ X) / max(1, len(X))
    lam = reg_frac * float(np.trace(A)) / d
    return np.linalg.solve(A + lam * np.eye(d), X.mean(0)).astype(np.float32)


# ==============================================================================
# 2. Unified GPU Model Helpers (Llama / Qwen2 / GPT-NeoX)
# ==============================================================================

def load_hf_model(model_id: str, multi_gpu: bool = False):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    dtype_kw = {"dtype": DTYPE} if "dtype" in sig.parameters else {"torch_dtype": DTYPE}
    if multi_gpu and torch.cuda.is_available():
        mod = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", low_cpu_mem_usage=True, **dtype_kw)
    else:
        mod = AutoModelForCausalLM.from_pretrained(model_id, low_cpu_mem_usage=True, **dtype_kw).to(DEVICE)
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod, tok


def get_arch_hooks(model):
    mt = model.config.model_type
    if mt in ("llama", "qwen2", "mistral"):
        return lambda l: model.model.layers[l].mlp, model.model.norm, len(model.model.layers), "swiglu"
    elif mt == "gpt_neox":
        return lambda l: model.gpt_neox.layers[l].mlp, model.gpt_neox.final_layer_norm, len(model.gpt_neox.layers), "neox_gelu"
    raise ValueError(f"Unsupported model_type={mt}")


def model_input_device(model):
    return next(model.parameters()).device


def collect_states_gpu(model, tok, texts: Sequence[str], layers: Sequence[int], batch: int = 24) -> dict:
    get_mlp, final_norm, _, _ = get_arch_hooks(model)
    cap, out = {}, {k: [None] * len(texts) for k in [*layers, "resid"]}
    hooks = [get_mlp(l).register_forward_hook(lambda _m, i, _o, l=l: cap.__setitem__(l, i[0].detach().float().cpu())) for l in layers]
    hooks.append(final_norm.register_forward_hook(lambda _m, i, _o: cap.__setitem__("resid", i[0].detach().float().cpu())))
    tok.padding_side = "right"
    in_dev = model_input_device(model)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(in_dev)
            model.base_model(**enc)
            last = enc["attention_mask"].sum(1).cpu() - 1
            for k in out:
                for row, i in enumerate(idx):
                    out[k][i] = cap[k][row, last[row]].numpy().copy()
    finally:
        for h in hooks:
            h.remove()
    return {k: np.stack(v) for k, v in out.items()}


def collect_all_neutral_gpu(model, tok, texts: Sequence[str], layer: int) -> np.ndarray:
    get_mlp, _, _, _ = get_arch_hooks(model)
    xs = []
    hook = get_mlp(layer).register_forward_hook(
        lambda _m, i, _o: xs.append(i[0].detach().float().cpu().reshape(-1, i[0].shape[-1]).numpy())
    )
    in_dev = model_input_device(model)
    try:
        for t in texts:
            enc = tok(t, return_tensors="pt").to(in_dev)
            model.base_model(**enc)
    finally:
        hook.remove()
    return np.concatenate(xs, axis=0)


def compute_ppl_gpu(model, tok, texts: Sequence[str]) -> float:
    nll, ntok = 0.0, 0
    in_dev = model_input_device(model)
    for t in texts:
        enc = tok(t, return_tensors="pt").to(in_dev)
        lg = model(**enc).logits.float()
        shift_lg = lg[:, :-1, :].contiguous()
        shift_lbl = enc["input_ids"][:, 1:].to(shift_lg.device).contiguous()
        loss = F.cross_entropy(shift_lg.view(-1, shift_lg.size(-1)), shift_lbl.view(-1), reduction="sum")
        nll += float(loss.item())
        ntok += int(shift_lbl.numel())
    return math.exp(nll / max(1, ntok))


def find_quiet_units_gpu(model, X_neu: np.ndarray, layer: int, k: int) -> np.ndarray:
    get_mlp, _, _, kind = get_arch_hooks(model)
    mlp = get_mlp(layer)
    dev = next(mlp.parameters()).device
    dt = next(mlp.parameters()).dtype
    x_t = torch.tensor(X_neu, device=dev, dtype=dt)
    if kind == "swiglu":
        h = (F.silu(mlp.gate_proj(x_t)) * mlp.up_proj(x_t)).abs().mean(0).float().cpu().numpy()
        out_n = mlp.down_proj.weight.detach().float().cpu().norm(dim=0).numpy()
    else:
        h = F.gelu(mlp.dense_h_to_4h(x_t)).abs().mean(0).float().cpu().numpy()
        out_n = mlp.dense_4h_to_h.weight.detach().float().cpu().norm(dim=0).numpy()
    return np.argsort(h * out_n)[:k]


# ==============================================================================
# 3. Hardware-Native Compilers: Distractor-Suppressed SwiGLU (K+1) & GELU (2K+1)
# ==============================================================================

def compile_swiglu_calibrated(model, tok, W_B: np.ndarray, X_task: np.ndarray, X_neu: np.ndarray, R_task: np.ndarray, class_tokens: Sequence[str]):
    K = len(class_tokens)
    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in class_tokens]
    w_raw = fit_homogeneous_gate(X_task, X_neu)
    u_all = fit_implicit_constant(np.vstack([X_task, X_neu]))
    neg_hi = float(np.percentile(X_neu @ w_raw, 99.5))
    pos_lo = float(np.percentile(X_task @ w_raw, 5.0))
    w_sh = w_raw - (neg_hi + 0.35 * (pos_lo - neg_hi)) * u_all
    w_sh /= (np.linalg.norm(w_sh) + 1e-8)

    def gq(w):
        p, n = X_task @ w, X_neu @ w
        if p.mean() <= 0:
            return -1e9
        nm = float(np.percentile(n, 99.5))
        return (float(np.median(p)) - nm) / (float(np.std(p)) + float(np.std(n)) + 1e-6) if nm < 0 else -abs(nm)

    w_gate = w_sh if gq(w_sh) >= gq(w_raw) else w_raw
    p_v, n_v = X_task @ w_gate, X_neu @ w_gate
    beta = 4.5 / max(float(p_v.mean()), 1e-4)
    for _ in range(25):
        if float(np.percentile(n_v * beta, 99.5)) <= -9.5 or float(p_v.mean() * beta) > 35.0:
            break
        beta *= 1.25
    g_vec = (beta * w_gate).astype(np.float32)
    mean_silu = max(float(F.silu(torch.tensor(X_task @ g_vec)).mean().item()), 0.5)
    u_task = fit_implicit_constant(X_task)

    _, final_norm, _, _ = get_arch_hooks(model)
    U_full = model.get_output_embeddings().weight.detach().float().cpu()
    W_lm = U_full.numpy()
    W_lm_m = W_lm.mean(0)
    g_norm = final_norm.weight.detach().float().cpu().numpy()

    def mk_u(vec):
        v = g_norm * vec
        return v / (np.linalg.norm(v) + 1e-8)

    v_raw = np.stack([mk_u(W_lm[cid] - W_lm_m) for cid in cls_ids])
    v_mode = v_raw.mean(0)
    v_mode /= (np.linalg.norm(v_mode) + 1e-8)
    v_cls = np.stack([(v_raw[c] - v_raw.mean(0)) / (np.linalg.norm(v_raw[c] - v_raw.mean(0)) + 1e-8) for c in range(K)])

    eps = float(getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6)))
    norm_cpu = lambda h: (h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + eps)) * torch.tensor(g_norm)
    r_sub = torch.tensor(R_task[:24], dtype=torch.float32)
    rms_h = float(torch.sqrt(r_sub.pow(2).mean(-1)).mean().item())
    d_m = r_sub.shape[-1]

    mask_nc = torch.ones(U_full.shape[0], dtype=torch.bool)
    mask_nc[cls_ids] = False
    base_lg = norm_cpu(r_sub) @ U_full.T
    prior = base_lg[:, cls_ids].mean(0).numpy()
    prior -= prior.mean()
    nc_mean = base_lg.mean(0).clone()
    nc_mean[cls_ids] = -1e9
    top_comp = torch.topk(nc_mean, k=8).indices.tolist()

    v_comp = np.stack([mk_u(W_lm[cid] - W_lm_m) for cid in top_comp]).mean(0)
    v_comp /= (np.linalg.norm(v_comp) + 1e-8)
    v_mode_c = v_mode - 0.30 * v_comp
    for c in range(K):
        v_mode_c = v_mode_c - float(np.dot(v_mode_c, v_cls[c])) * v_cls[c]
    v_mode_c /= (np.linalg.norm(v_mode_c) + 1e-8)

    cls_gain = float(np.mean([(v_cls[c] * g_norm) @ (W_lm[cls_ids[c]] - W_lm_m) for c in range(K)]))
    vm_t, vc_t = torch.tensor(v_mode_c, dtype=torch.float32), torch.tensor(v_cls, dtype=torch.float32)

    def mk_mode(rm: float):
        re_ = float(np.sqrt(rms_h ** 2 + (rm ** 2) / d_m))
        vm = rm * vm_t
        for c in range(K):
            vm = vm - float(np.clip(prior[c] * re_ / max(cls_gain, 0.25), -0.40 * rm, 0.40 * rm)) * vc_t[c]
        return vm, re_

    cand_r = np.linspace(1.2 * rms_h, 8.0 * rms_h, 16)
    best_rm, best_m = float(cand_r[0]), -1e9
    for r_try in cand_r:
        vm, _ = mk_mode(float(r_try))
        lg = norm_cpu(r_sub + vm.unsqueeze(0)) @ U_full.T
        m = float((lg[:, cls_ids].mean(-1) - lg[:, mask_nc].max(-1).values).mean().item())
        if m > best_m:
            best_m, best_rm = m, float(r_try)
        if m >= 4.5:
            best_m, best_rm = m, float(r_try)
            break

    vm_bal, rms_eff = mk_mode(best_rm)
    a_c = 7.0 / max(cls_gain, 0.2)
    cls_norm = float(np.clip(a_c * rms_eff / np.sqrt(max(0.25, 1.0 - (a_c ** 2) / d_m)), 2.0, best_rm * 0.85))

    gates, ups, downs = [g_vec], [(u_task / mean_silu).astype(np.float32)], [vm_bal.numpy().astype(np.float32)]
    for c in range(K):
        wc = W_B[:, c].astype(np.float32)
        proj = X_task @ wc
        gates.append(g_vec)
        ups.append(((wc - float(proj.mean()) * u_task) / (max(float(proj.std()), 1e-4) * mean_silu)).astype(np.float32))
        downs.append((cls_norm * v_cls[c]).astype(np.float32))
    return np.stack(gates), np.stack(ups), np.stack(downs)


def compile_gelu_neox(model, tok, W_B: np.ndarray, X_task: np.ndarray, X_neu: np.ndarray, R_task: np.ndarray, class_tokens: Sequence[str]):
    K = len(class_tokens)
    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in class_tokens]
    w_ctx = ridge_discriminant(X_task, X_neu, reg_frac=0.05)
    p_ctx, n_ctx = X_task @ w_ctx, X_neu @ w_ctx
    tau_ctx = float(np.percentile(n_ctx, 99.5)) + 0.35 * (float(np.percentile(p_ctx, 5.0)) - float(np.percentile(n_ctx, 99.5)))
    beta_ctx = 5.0 / max(float(np.mean(p_ctx - tau_ctx)), 1e-3)
    while float(np.percentile((n_ctx - tau_ctx) * beta_ctx, 99.5)) > -5.5 and beta_ctx < 200.0:
        beta_ctx *= 1.25
    k_ctx = (beta_ctx * w_ctx).astype(np.float32)
    b_ctx = float(-beta_ctx * tau_ctx)
    mean_c = max(float(np.mean(X_task @ k_ctx + b_ctx)), 1.0)

    _, final_norm, _, _ = get_arch_hooks(model)
    U_full = model.get_output_embeddings().weight.detach().float().cpu()
    W_lm = U_full.numpy()
    W_lm_m = W_lm.mean(0)
    g_ln = final_norm.weight.detach().float().cpu().numpy()
    b_ln = final_norm.bias.detach().float().cpu().numpy()

    def mk_u(vec):
        v = g_ln * vec
        v = v - v.mean()
        return v / (np.linalg.norm(v) + 1e-8)

    v_raw = np.stack([mk_u(W_lm[cid] - W_lm_m) for cid in cls_ids])
    v_mode = v_raw.mean(0)
    v_mode = (v_mode - v_mode.mean()) / (np.linalg.norm(v_mode - v_mode.mean()) + 1e-8)
    v_cls = np.stack([(v_raw[c] - v_raw.mean(0) - (v_raw[c] - v_raw.mean(0)).mean()) / (np.linalg.norm(v_raw[c] - v_raw.mean(0) - (v_raw[c] - v_raw.mean(0)).mean()) + 1e-8) for c in range(K)])

    mode_gain = float(np.mean([(v_mode * g_ln) @ (W_lm[cid] - W_lm_m) for cid in cls_ids]))
    cls_gain = float(np.mean([(v_cls[c] * g_ln) @ (W_lm[cls_ids[c]] - W_lm_m) for c in range(K)]))

    r_sub = torch.tensor(R_task[:24], dtype=torch.float32)
    resid_std = float(r_sub.std(dim=-1).median().item())
    ln_cpu = lambda h: F.layer_norm(h, (h.shape[-1],), torch.tensor(g_ln), torch.tensor(b_ln))
    prior = (ln_cpu(r_sub) @ U_full[cls_ids].T).mean(0).numpy()
    prior -= prior.mean()

    a_mode = (10.5 * resid_std / max(mode_gain, 0.5)) / mean_c
    a_cls = 0.5 * (7.0 * resid_std / max(cls_gain, 0.5))
    v_mode_bal = a_mode * v_mode
    for c in range(K):
        sh = float(np.clip((prior[c] * resid_std / max(cls_gain, 0.5)) / mean_c, -0.4 * a_mode, 0.4 * a_mode))
        v_mode_bal = v_mode_bal - sh * v_cls[c]

    keys, biases, vals = [k_ctx], [b_ctx], [v_mode_bal.astype(np.float32)]
    for c in range(K):
        wc = W_B[:, c].astype(np.float32)
        wc = wc - float(np.dot(wc, w_ctx)) * w_ctx
        wc /= (np.linalg.norm(wc) + 1e-8)
        proj = X_task @ wc
        tau_c, sc_c = float(proj.mean()), max(float(proj.std()), 1e-4)
        k_s = (wc / sc_c).astype(np.float32)
        b_s = float(-tau_c / sc_c)
        keys.extend([(k_ctx + k_s).astype(np.float32), (k_ctx - k_s).astype(np.float32)])
        biases.extend([b_ctx + b_s, b_ctx - b_s])
        vals.extend([(a_cls * v_cls[c]).astype(np.float32), (-a_cls * v_cls[c]).astype(np.float32)])
    return np.stack(keys), np.array(biases, dtype=np.float32), np.stack(vals)


# ==============================================================================
# 4. Load Official Datasets (AG-News 8 draws + DBPedia-14 5 draws + WikiText-2)
# ==============================================================================

print("[Datasets] Loading AG-News, DBPedia-14, and WikiText-2...", flush=True)
ag = load_dataset("fancyzhx/ag_news")
ag_tr = [(clean_text(t, 180), int(l)) for t, l in zip(ag["train"]["text"], ag["train"]["label"]) if len(t) >= 40]
ag_te = [(clean_text(t, 180), int(l)) for t, l in zip(ag["test"]["text"], ag["test"]["label"]) if len(t) >= 40]
c0_x, c0_y = stratified_sample(ag_tr, 4, 20, seed=42)
used = set(c0_x)
px, py = stratified_sample([r for r in ag_tr if r[0] not in used], 4, 20 * 10, seed=7)
ag_draws = [(c0_x, c0_y)]
for s in range(7):
    idx = np.concatenate([np.arange(c * 200 + s * 20, c * 200 + (s + 1) * 20) for c in range(4)])
    ag_draws.append(([px[i] for i in idx], py[idx]))
ag_tx, ag_ty = stratified_sample(ag_te, 4, 250, seed=123)  # 1,000 test

db = load_dataset("fancyzhx/dbpedia_14")
rng_db = np.random.default_rng(42)
tr_idx = rng_db.choice(len(db["train"]), size=8000, replace=False)
te_idx = rng_db.choice(len(db["test"]), size=4000, replace=False)
db_tr = [(clean_text(f"{db['train'][int(i)]['title']}: {db['train'][int(i)]['content']}", 180), int(db["train"][int(i)]["label"])) for i in tr_idx]
db_te = [(clean_text(f"{db['test'][int(i)]['title']}: {db['test'][int(i)]['content']}", 180), int(db["test"][int(i)]["label"])) for i in te_idx]
dpx, dpy = stratified_sample(db_tr, 14, 15 * 5, seed=42)
db_draws = []
for s in range(5):
    idx = np.concatenate([np.arange(c * 75 + s * 15, c * 75 + (s + 1) * 15) for c in range(14)])
    db_draws.append(([dpx[i] for i in idx], dpy[idx]))
db_tx, db_ty = stratified_sample(db_te, 14, 50, seed=123)  # 700 test

wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
wt_tr = [clean_text(r["text"], 220) for r in wt["train"] if r["text"].strip() and not r["text"].strip().startswith("=") and len(r["text"].strip()) >= 90]
wt_va = [clean_text(r["text"], 280) for r in wt["validation"] if r["text"].strip() and not r["text"].strip().startswith("=") and len(r["text"].strip()) >= 100]
rng_w = np.random.default_rng(42)
ti = rng_w.choice(len(wt_tr), size=136, replace=False)
anchors, neutral = [wt_tr[int(i)] for i in ti[:120]], [wt_tr[int(i)] for i in ti[120:136]]
wt_val = [wt_va[int(i)] for i in rng_w.choice(len(wt_va), size=30, replace=False)]

TASKS = {
    "ag_news": {
        "K": 4, "n_draws": 8,
        "classes": [" world", " sports", " business", " science"],
        "fmt": lambda t: f"Article: {t}\nCategory:",
        "draws": ag_draws, "test_x": ag_tx, "test_y": ag_ty,
    },
    "dbpedia14": {
        "K": 14, "n_draws": 5,
        "classes": [" company", " school", " artist", " athlete", " politics", " transport", " building",
                    " nature", " village", " animal", " plant", " album", " film", " book"],
        "fmt": lambda t: f"Entry: {t}\nOntology:",
        "draws": db_draws, "test_x": db_tx, "test_y": db_ty,
    },
}


# ==============================================================================
# 5. Main 1.4B - 7.6B Cross-Architecture GPU Benchmark Loop
# ==============================================================================

MODEL_PAIRS = [
    ("smol1.7b_to_qwen1.5b",  "HuggingFaceTB/SmolLM2-1.7B-Instruct", [16, 19, 21, 23], "Qwen/Qwen2.5-1.5B",          False),
    ("qwen1.5b_to_smol1.7b",  "Qwen/Qwen2.5-1.5B",                   [18, 22, 25, 27], "HuggingFaceTB/SmolLM2-1.7B", False),
    ("qwen3b_to_smol1.7b",    "Qwen/Qwen2.5-3B",                     [24, 28, 32, 35], "HuggingFaceTB/SmolLM2-1.7B", False),
    ("qwen1.5b_to_pythia1.4b","Qwen/Qwen2.5-1.5B",                   [18, 22, 25, 27], "EleutherAI/pythia-1.4b",     False),
    ("qwen7b_to_smol1.7b",    "Qwen/Qwen2.5-7B",                     [18, 22, 25, 27], "HuggingFaceTB/SmolLM2-1.7B", True),
]

all_results = {"experiment": "TTL 1.4B-7.6B Cross-Architecture GPU Scaling Suite", "pairs": {}}

for pair_key, donor_id, cand_layers, rec_id, use_multi_gpu in MODEL_PAIRS:
    t0 = time.time()
    print(f"\n================ {pair_key}: {donor_id} -> {rec_id} ================", flush=True)
    try:
        # Step 1: Collect Donor states once across both tasks
        d_mod, d_tok = load_hf_model(donor_id, multi_gpu=use_multi_gpu)
        d_params = sum(p.numel() for p in d_mod.parameters())
        d_hidden = int(d_mod.config.hidden_size)
        wt_A = collect_states_gpu(d_mod, d_tok, anchors, cand_layers, batch=16 if use_multi_gpu else 32)
        A_tasks = {}
        for tname, sp in TASKS.items():
            A_tasks[tname] = {
                "draws": [collect_states_gpu(d_mod, d_tok, [sp["fmt"](t) for t in x], cand_layers, batch=16 if use_multi_gpu else 32) for x, _ in sp["draws"]],
                "test": collect_states_gpu(d_mod, d_tok, [sp["fmt"](t) for t in sp["test_x"]], cand_layers, batch=16 if use_multi_gpu else 32),
            }
        del d_mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  [Donor {d_params/1e9:.2f}B, d={d_hidden}] states cached ({time.time() - t0:.1f}s)", flush=True)

        # Step 2: Load Recipient & collect states
        r_mod, r_tok = load_hf_model(rec_id, multi_gpu=False)
        r_params = sum(p.numel() for p in r_mod.parameters())
        r_hidden = int(r_mod.config.hidden_size)
        get_mlp, final_norm, n_layers, mlp_kind = get_arch_hooks(r_mod)
        rec_l = n_layers - 1
        mlp = get_mlp(rec_l)
        mlp_dev, mlp_dt = next(mlp.parameters()).device, next(mlp.parameters()).dtype

        wt_B = collect_states_gpu(r_mod, r_tok, anchors, [rec_l], batch=32)[rec_l]
        B_tasks = {}
        for tname, sp in TASKS.items():
            B_tasks[tname] = {
                "draws": [collect_states_gpu(r_mod, r_tok, [sp["fmt"](t) for t in x], [rec_l], batch=32) for x, _ in sp["draws"]],
                "test": collect_states_gpu(r_mod, r_tok, [sp["fmt"](t) for t in sp["test_x"]], [rec_l], batch=32),
            }
        X_neu = collect_all_neutral_gpu(r_mod, r_tok, neutral, rec_l)
        base_ppl = compute_ppl_gpu(r_mod, r_tok, wt_val)
        quiet_32 = find_quiet_units_gpu(r_mod, X_neu, rec_l, k=32)
        base_p = [p.clone() for p in mlp.parameters()]

        def restore():
            for p, b in zip(mlp.parameters(), base_p):
                p.copy_(b)

        U_full = r_mod.get_output_embeddings().weight.detach().float().cpu()
        if mlp_kind == "swiglu":
            g_n = final_norm.weight.detach().float().cpu()
            eps = float(getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6)))
            norm_cpu = lambda h: (h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + eps)) * g_n
        else:
            g_n = final_norm.weight.detach().float().cpu()
            b_n = final_norm.bias.detach().float().cpu()
            norm_cpu = lambda h: F.layer_norm(h, (h.shape[-1],), g_n, b_n)

        pair_tasks_out = {}
        for tname, sp in TASKS.items():
            K = sp["K"]
            n_u = (K + 1) if mlp_kind == "swiglu" else (2 * K + 1)
            quiet = quiet_32[:n_u]
            cls_ids = [r_tok.encode(c, add_special_tokens=False)[0] for c in sp["classes"]]
            ty = sp["test_y"]
            tx_t = torch.tensor(B_tasks[tname]["test"][rec_l], device=mlp_dev, dtype=mlp_dt)
            tr_t = torch.tensor(B_tasks[tname]["test"]["resid"], dtype=torch.float32)
            mlp_base = mlp(tx_t).detach().float().cpu()

            def eval_r(rt: torch.Tensor):
                hn = norm_cpu(rt)
                kw = 100.0 * float(((hn @ U_full[cls_ids].T).argmax(1).numpy() == ty).mean())
                t1_hits = 0
                for s_i in range(0, len(hn), 100):
                    preds = (hn[s_i:s_i + 100] @ U_full.T).argmax(1).numpy()
                    for j, pid in enumerate(preds):
                        if int(pid) == cls_ids[int(ty[s_i + j])]:
                            t1_hits += 1
                return round(kw, 1), round(100.0 * t1_hits / len(ty), 1)

            # Automatic zero-recipient-label donor layer selection on draw 0
            lsel = {}
            best_l, best_sc = cand_layers[0], -1e9
            y0 = sp["draws"][0][1]
            HB0 = B_tasks[tname]["draws"][0][rec_l]
            for l in cand_layers:
                HA0 = A_tasks[tname]["draws"][0][l]
                Ml, _, r2l = fit_cross_arch_translator(np.vstack([wt_B, HB0]), np.vstack([wt_A[l], HA0]))
                WA0, _, cvl = fit_cv_multiclass_ridge(HA0, y0, K)
                sc_cos = task_subspace_cos(HB0, HA0, WA0, Ml)
                j_sc = sc_cos * (cvl / 100.0)
                lsel[str(l)] = {"global_r2": r2l, "donor_cv": cvl, "task_sub_cos": round(sc_cos, 4), "joint_score": round(j_sc, 4)}
                if j_sc > best_sc:
                    best_sc, best_l = j_sc, l

            def run_w(W, Xt, Rt, do_ppl=False):
                restore()
                if mlp_kind == "swiglu":
                    gs, us, ds = compile_swiglu_calibrated(r_mod, r_tok, unit_cols(W), Xt, X_neu, Rt, sp["classes"])
                    mlp.gate_proj.weight[quiet] = torch.tensor(gs, device=mlp_dev, dtype=mlp_dt)
                    mlp.up_proj.weight[quiet] = torch.tensor(us, device=mlp_dev, dtype=mlp_dt)
                    mlp.down_proj.weight[:, quiet] = torch.tensor(ds.T, device=mlp_dev, dtype=mlp_dt)
                else:
                    ks, bs, vs = compile_gelu_neox(r_mod, r_tok, unit_cols(W), Xt, X_neu, Rt, sp["classes"])
                    mlp.dense_h_to_4h.weight[quiet] = torch.tensor(ks, device=mlp_dev, dtype=mlp_dt)
                    mlp.dense_h_to_4h.bias[quiet] = torch.tensor(bs, device=mlp_dev, dtype=mlp_dt)
                    mlp.dense_4h_to_h.weight[:, quiet] = torch.tensor(vs.T, device=mlp_dev, dtype=mlp_dt)
                kw, t1 = eval_r(tr_t - mlp_base + mlp(tx_t).detach().float().cpu())
                dp = round(compute_ppl_gpu(r_mod, r_tok, wt_val) - base_ppl, 4) if do_ppl else None
                restore()
                return kw, t1, dp

            base_kw, _ = eval_r(tr_t)
            runs = {k: [] for k in ("base", "base_prior_corrected", "random_control", "ttl", "ttl_disjoint", "same_model_oracle", "donor_probe")}
            d0_dppl = None
            n_d = sp["n_draws"]
            for s in range(n_d):
                _, y = sp["draws"][s]
                HA, HB, RB = A_tasks[tname]["draws"][s][best_l], B_tasks[tname]["draws"][s][rec_l], B_tasks[tname]["draws"][s]["resid"]
                o = (s + 1) % n_d
                HAo, HBo, RBo = A_tasks[tname]["draws"][o][best_l], B_tasks[tname]["draws"][o][rec_l], B_tasks[tname]["draws"][o]["resid"]

                WA, _, _ = fit_cv_multiclass_ridge(HA, y, K)
                M_pub = fit_cross_arch_translator(np.vstack([wt_B, HB]), np.vstack([wt_A[best_l], HA]))[0]
                M_dis = fit_cross_arch_translator(np.vstack([wt_B, HBo]), np.vstack([wt_A[best_l], HAo]))[0]
                W_rnd = np.random.default_rng(7000 + s).standard_normal((HB.shape[1], K)).astype(np.float32)
                W_orc, _, _ = fit_cv_multiclass_ridge(HB, y, K)

                prior = (norm_cpu(torch.tensor(RB, dtype=torch.float32)) @ U_full[cls_ids].T).mean(0).numpy()
                pr_kw = round(100.0 * float((((norm_cpu(tr_t) @ U_full[cls_ids].T).numpy() - prior).argmax(1) == ty).mean()), 1)
                dn_kw = round(100.0 * float((((A_tasks[tname]["test"][best_l] - HA.mean(0)) @ WA).argmax(1) == ty).mean()), 1)

                tkw, tt1, dp = run_w(M_pub @ WA, HB, RB, do_ppl=(s == 0))
                if s == 0:
                    d0_dppl = dp
                dkw, dt1, _ = run_w(M_dis @ WA, HBo, RBo)
                rkw, rt1, _ = run_w(W_rnd, HB, RB)
                okw, ot1, _ = run_w(W_orc, HB, RB)

                runs["base"].append((base_kw, 0.0))
                runs["base_prior_corrected"].append((pr_kw, 0.0))
                runs["random_control"].append((rkw, rt1))
                runs["ttl"].append((tkw, tt1))
                runs["ttl_disjoint"].append((dkw, dt1))
                runs["same_model_oracle"].append((okw, ot1))
                runs["donor_probe"].append((dn_kw, dn_kw))

            summ = {
                k: {
                    "kway_mean": round(float(np.mean([v[0] for v in vs])), 1),
                    "kway_sd": round(float(np.std([v[0] for v in vs], ddof=1)), 1),
                    "top1_mean": round(float(np.mean([v[1] for v in vs])), 1),
                    "top1_sd": round(float(np.std([v[1] for v in vs], ddof=1)), 1),
                }
                for k, vs in runs.items()
            }
            w_per_u = 3 * r_hidden if mlp_kind == "swiglu" else (2 * r_hidden + 1)
            pct_w = round(100.0 * (n_u * w_per_u) / r_params, 5)
            pair_tasks_out[tname] = {
                "K": K, "n_draws": n_d, "n_test": int(len(ty)), "selected_donor_layer": best_l,
                "n_units": n_u, "pct_weights": pct_w, "draw0_ppl_delta": d0_dppl,
                "layer_selection_draw0": lsel, "summary": summ,
            }
            print(
                f"  [{pair_key} | {tname:<9} L{best_l} u={n_u:2d} ({pct_w:.5f}%)] "
                f"Base={summ['base']['kway_mean']:4.1f} | PriorRem={summ['base_prior_corrected']['kway_mean']:4.1f} | "
                f"Rand={summ['random_control']['kway_mean']:4.1f} | "
                f"TTL={summ['ttl']['kway_mean']:5.1f}+-{summ['ttl']['kway_sd']:3.1f} (T1={summ['ttl']['top1_mean']:4.1f}) | "
                f"Disj={summ['ttl_disjoint']['kway_mean']:5.1f} | Oracle={summ['same_model_oracle']['kway_mean']:5.1f} | "
                f"Donor={summ['donor_probe']['kway_mean']:5.1f} | dPPL={d0_dppl:+.4f}",
                flush=True,
            )

        all_results["pairs"][pair_key] = {
            "donor": donor_id, "donor_params": d_params, "donor_hidden": d_hidden,
            "recipient": rec_id, "recipient_params": r_params, "recipient_hidden": r_hidden,
            "recipient_mlp": mlp_kind, "base_wikitext2_ppl": round(base_ppl, 3),
            "tasks": pair_tasks_out, "wall_time_s": round(time.time() - t0, 1),
        }
        with open(OUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"  Saved checkpoint -> {OUT_JSON} ({time.time() - t0:.1f}s)", flush=True)

        del r_mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  [WARN] Pair {pair_key} skipped/failed: {e}", flush=True)
        traceback.print_exc()
        all_results["pairs"][pair_key] = {"error": str(e)}
        with open(OUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print(f"\n=== ALL DONE! Final JSON at {OUT_JSON} ===", flush=True)
