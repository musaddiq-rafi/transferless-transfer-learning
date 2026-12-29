"""
Isolated computational cost benchmark: TTL (0-gradient, cross-architecture) vs.
Tuned Neutral-KL Rank-8 LoRA on GPT-2 AG-News (same hardware, same 16 WikiText-2 passages).

Runs each method in an isolated child process so peak resident memory (ru_maxrss) and
wall-clock latency are measured cleanly without shared cache/memory contamination.
Saves verified measurements to results/compute_cost_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(ROOT, "results", "compute_cost_results.json")
DONOR_CACHE = "/tmp/ttl_cost_donor_states.npz"  # written by the "ttl" worker, read by "ttl_cached"


def clean_text(s: str, max_chars: int = 180) -> str:
    import re
    s = re.sub(r"\s+", " ", s.replace("\\", " ")).strip()
    return s[:max_chars].rsplit(" ", 1)[0].strip() if len(s) > max_chars else s


def load_agnews_and_wt():
    ag = load_dataset("fancyzhx/ag_news")
    tr = [(clean_text(t, 180), int(l)) for t, l in zip(ag["train"]["text"], ag["train"]["label"]) if len(t) >= 40]
    rng = np.random.default_rng(42)
    by_c = {c: [] for c in range(4)}
    for t, l in tr:
        by_c[l].append(t)
    xs, ys = [], []
    for c in range(4):
        for i in rng.choice(len(by_c[c]), size=20, replace=False):
            xs.append(by_c[c][int(i)])
            ys.append(c)

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_tr = [
        clean_text(r["text"], 220)
        for r in wt["train"]
        if r["text"].strip() and not r["text"].strip().startswith("=") and len(r["text"].strip()) >= 90
    ]
    rng_w = np.random.default_rng(42)
    ti = rng_w.choice(len(wt_tr), size=136, replace=False)
    anchors = [wt_tr[int(i)] for i in ti[:120]]
    neutral = [wt_tr[int(i)] for i in ti[120:136]]
    prompts = [f"Article: {t}\nCategory:" for t in xs]
    return prompts, np.array(ys, dtype=np.int64), anchors, neutral


def peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in kilobytes
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def measure_ttl(cached_donor: bool = False):
    sys.path.insert(0, ROOT)
    from benchmark_public import fit_cv_multiclass_ridge
    from sandbox import GradientForbiddenError, TTLSandbox
    from smoke_test_b import fit_cross_arch_translator
    from smoke_test_c import build_multiclass_diff_kv_circuit

    prompts, y, anchors, neutral = load_agnews_and_wt()
    class_tokens = [" world", " sports", " business", " science"]
    tracemalloc.start()
    t_total0 = time.perf_counter()

    # 1. Donor forward passes + donor linear probe (layer 27)
    t0 = time.perf_counter()
    if cached_donor:
        with np.load(DONOR_CACHE) as z:
            wt_A, H_A = z["wt_A"], z["H_A"]
    else:
        sb_donor = TTLSandbox("HuggingFaceTB/SmolLM2-135M-Instruct")
        wt_A = sb_donor.collect_mlp_inputs(anchors, [27], position="last")[27]
        H_A = sb_donor.collect_mlp_inputs(prompts, [27], position="last")[27]
        del sb_donor
    t_donor_fwd = time.perf_counter() - t0

    t0 = time.perf_counter()
    W_A, reg_a, cv_a = fit_cv_multiclass_ridge(H_A, y, num_classes=4)
    t_donor_probe = time.perf_counter() - t0

    # 2. Recipient forward passes (anchors + unlabeled prompts + 16 neutral passages)
    t0 = time.perf_counter()
    sb_rec = TTLSandbox("openai-community/gpt2")
    wt_B = sb_rec.collect_mlp_inputs(anchors, [11], position="last")[11]
    H_B = sb_rec.collect_mlp_inputs(prompts, [11], position="last")[11]
    X_neu = sb_rec.collect_mlp_inputs(neutral, [11], position="all")[11]
    t_rec_fwd = time.perf_counter() - t0

    # 3. Closed-form alignment map M, pullback W_B, quiet-unit selection, and weight folding
    t0 = time.perf_counter()
    M, reg_m, cv_cos, r2_m = fit_cross_arch_translator(np.vstack([wt_B, H_B]), np.vstack([wt_A, H_A]))
    W_B = M @ W_A
    W_B = W_B / (np.linalg.norm(W_B, axis=0, keepdims=True) + 1e-8)
    t_align = time.perf_counter() - t0

    t0 = time.perf_counter()
    quiet_idx, _ = sb_rec.find_quiet_mlp_units(neutral, 11, k=9)
    ks, bs, vs, diag = build_multiclass_diff_kv_circuit(
        sb_rec, W_B, H_B, X_neu, prompts, class_tokens, target_mode_logit=10.5, target_cls_logit=7.0
    )
    edit_rec = sb_rec.apply_mlp_kv_patch(11, quiet_idx, ks, bs, vs, description="cost_bench_agnews")
    patch_path = "/tmp/ttl_cost_bench.ttlpatch.npz"
    np.savez(patch_path, layer=np.int32(11), neuron_indices=quiet_idx, keys=ks, biases=bs, values=vs)
    patch_kb = round(os.path.getsize(patch_path) / 1024.0, 1)
    os.remove(patch_path)
    t_compile = time.perf_counter() - t0

    t_total = time.perf_counter() - t_total0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if not cached_donor:
        np.savez(DONOR_CACHE, wt_A=wt_A, H_A=H_A)

    return {
        "method": "TTL (SmolLM2-135M -> GPT-2, AG-News, 9 quiet units)",
        "training_steps": 0,
        "gradient_computation": False,
        "runtime_hooks": False,
        "recipient_labels": 0,
        "edited_params": edit_rec.weights_touched,
        "edited_pct": round(sb_rec.stats.pct_weights_touched, 5),
        "artifact_size_kb": patch_kb,
        "donor_forward_s": round(t_donor_fwd, 2),
        "donor_probe_s": round(t_donor_probe, 3),
        "recipient_forward_s": round(t_rec_fwd, 2),
        "alignment_solve_s": round(t_align, 3),
        "quiet_scan_and_compile_s": round(t_compile, 2),
        "closed_form_math_total_s": round(t_donor_probe + t_align + t_compile, 2),
        "total_wall_time_s": round(t_total, 2),
        "peak_rss_mb": peak_rss_mb(),
        "python_peak_mb": round(py_peak / (1024 * 1024), 1),
        "translator_r2": round(r2_m, 4),
        "donor_cv_acc": cv_a,
    }


def measure_lora(neutral_kl: bool = True, epochs: int = 8, lr: float = 3e-4, lam_kl: float = 2.0, kl_every: int = 1):
    prompts, y, _, neutral = load_agnews_and_wt()
    class_tokens = [" world", " sports", " business", " science"]
    tracemalloc.start()
    t_total0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in class_tokens]
    total_params = sum(p.numel() for p in model.parameters())

    # Wrap layers 10-11 MLP c_fc and c_proj with rank-8 LoRA (exact match to Table 3)
    class LoRAConv1D(nn.Module):
        def __init__(self, base, r=8, alpha=16.0):
            super().__init__()
            self.base = base
            in_f, out_f = base.weight.shape
            self.A = nn.Parameter(torch.randn(in_f, r) * 0.01)
            self.B = nn.Parameter(torch.zeros(r, out_f))
            self.scale = alpha / r

        def forward(self, x):
            return self.base(x) + (x @ self.A @ self.B) * self.scale

    lora_params = []
    for l in (10, 11):
        blk = model.transformer.h[l]
        blk.mlp.c_fc = LoRAConv1D(blk.mlp.c_fc, r=8, alpha=16.0)
        blk.mlp.c_proj = LoRAConv1D(blk.mlp.c_proj, r=8, alpha=16.0)
        lora_params.extend([blk.mlp.c_fc.A, blk.mlp.c_fc.B, blk.mlp.c_proj.A, blk.mlp.c_proj.B])

    n_lora = sum(p.numel() for p in lora_params)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    # Pre-tokenize task prompts & neutral passages; compute base neutral log-probs for KL
    task_encs = [tok(p, return_tensors="pt") for p in prompts]
    neu_encs = [tok(t, return_tensors="pt") for t in neutral]
    base_neu_probs = []
    if neutral_kl:
        with torch.no_grad():
            for enc in neu_encs:
                lg = model(**enc).logits[0, :-1]
                base_neu_probs.append(F.softmax(lg, dim=-1).detach())

    t_train0 = time.perf_counter()
    rng = np.random.default_rng(42)
    steps = 0
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(prompts))
        for i in order:
            enc = task_encs[int(i)]
            logits = model(**enc).logits[0, -1]
            target = torch.tensor(cls_ids[int(y[int(i)])], dtype=torch.long)
            loss = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            if neutral_kl and steps % kl_every == 0:
                ni = (steps // kl_every) % len(neu_encs)
                n_lg = model(**neu_encs[ni]).logits[0, :-1]
                kl = F.kl_div(F.log_softmax(n_lg, dim=-1), base_neu_probs[ni], reduction="batchmean")
                loss = loss + lam_kl * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
    t_train = time.perf_counter() - t_train0
    t_total = time.perf_counter() - t_total0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Exact saved adapter size
    adapter_path = "/tmp/lora_cost_bench.npz"
    np.savez(adapter_path, **{f"p{k}": p.detach().numpy() for k, p in enumerate(lora_params)})
    adapter_kb = round(os.path.getsize(adapter_path) / 1024.0, 1)
    os.remove(adapter_path)

    return {
        "method": f"Rank-8 LoRA ({'Neutral-KL lam=' + str(lam_kl) + f' every {kl_every} step(s)' if neutral_kl else 'Standard MLP'}, {epochs} ep, lr={lr})",
        "training_steps": steps,
        "gradient_computation": True,
        "runtime_hooks": False,
        "recipient_labels": len(prompts),
        "edited_params": n_lora,
        "edited_pct": round(100.0 * n_lora / total_params, 5),
        "artifact_size_kb": adapter_kb,
        "training_loop_s": round(t_train, 2),
        "total_wall_time_s": round(t_total, 2),
        "peak_rss_mb": peak_rss_mb(),
        "python_peak_mb": round(py_peak / (1024 * 1024), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["ttl", "ttl_cached", "lora_std", "lora_kl", "lora_kl_every4"], default=None)
    args = ap.parse_args()

    if args.worker == "ttl":
        print("RESULT_JSON:" + json.dumps(measure_ttl()))
        return
    if args.worker == "ttl_cached":
        print("RESULT_JSON:" + json.dumps(measure_ttl(cached_donor=True)))
        return
    if args.worker == "lora_std":
        print("RESULT_JSON:" + json.dumps(measure_lora(neutral_kl=False, epochs=5, lr=3e-4)))
        return
    if args.worker == "lora_kl":
        print("RESULT_JSON:" + json.dumps(measure_lora(neutral_kl=True, epochs=8, lr=3e-4, lam_kl=2.0)))
        return
    if args.worker == "lora_kl_every4":
        print("RESULT_JSON:" + json.dumps(measure_lora(neutral_kl=True, epochs=8, lr=3e-4, lam_kl=2.0, kl_every=4)))
        return

    out = {
        "hardware": {
            "platform": platform.platform(),
            "cpu_cores": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "benchmarks": {},
    }
    for w in ("ttl", "ttl_cached", "lora_std", "lora_kl", "lora_kl_every4"):
        print(f"Running isolated cost worker: {w}...", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", w], capture_output=True, text=True, check=True)
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON:")][-1]
        res = json.loads(line.split("RESULT_JSON:", 1)[1])
        out["benchmarks"][w] = res
        print(" ", res, flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved compute cost benchmark -> {OUT_JSON}")


if __name__ == "__main__":
    main()
