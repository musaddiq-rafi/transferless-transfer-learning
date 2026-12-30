"""
Single-command reproduction of the primary cross-architecture TTL experiment:
  Donor:     HuggingFaceTB/SmolLM2-135M-Instruct (Llama, 30L, d=576, layer 27)
  Recipient: openai-community/gpt2               (GPT-2, 12L, d=768, layer 11, 9 quiet units)
  Benchmark: fancyzhx/ag_news (K=4, 80 donor-only calib, 200 official test) + WikiText-2 (30 val passages)

Reproduces:
  1. Gradient-free sandbox verification (.backward() blocked)
  2. Untouched Base GPT-2 & Base Label-Bias Removed (no weight edit)
  3. Matched Random-Direction Control (same 9 quiet units, same gate & mode unit)
  4. TTL Cross-Architecture Transfer (0 gradients, 0 GPT-2 labels)
  5. TTL Disjoint Alignment Prompts (0 label leakage)
  6. Same-Model Oracle (upper bound with 80 GPT-2 labels)
  7. Portable .ttlpatch.npz export & bit-exact reload verification

Usage:
  python reproduce_main.py
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np
import torch
from datasets import load_dataset

from benchmark_public import (
    AGNEWS_CLASSES,
    clean_text,
    evaluate_kway,
    fit_cv_multiclass_ridge,
    fmt_agnews,
    stratified_sample,
)
from sandbox import GradientForbiddenError, TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import build_multiclass_diff_kv_circuit


def main():
    ap = argparse.ArgumentParser(description="Reproduce primary SmolLM2 -> GPT-2 AG-News TTL experiment.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic dataset sampling seed (default: 42)")
    ap.add_argument("--n-test", type=int, default=200, help="Balanced test examples (default: 200 = 50/class)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=== Transferless Transfer Learning (TTL) — Primary AG-News Reproduction ===")
    print(f"Seed={args.seed} | Balanced test size={args.n_test} | PyTorch={torch.__version__}\n")

    # 1. Load official datasets with fixed seeds
    ag = load_dataset("fancyzhx/ag_news")
    ag_tr = [(clean_text(x["text"], 180), int(x["label"])) for x in ag["train"] if len(x["text"]) >= 40]
    ag_te = [(clean_text(x["text"], 180), int(x["label"])) for x in ag["test"] if len(x["text"]) >= 40]

    calib_x, calib_y = stratified_sample(ag_tr, 4, per_class=20, seed=args.seed)
    used = set(calib_x)
    disj_x, _ = stratified_sample([r for r in ag_tr if r[0] not in used], 4, per_class=20, seed=args.seed + 7)
    test_x, test_y = stratified_sample(ag_te, 4, per_class=args.n_test // 4, seed=args.seed)

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_tr = [
        clean_text(r["text"], 220)
        for r in wt["train"]
        if r["text"].strip() and not r["text"].strip().startswith("=") and len(r["text"].strip()) >= 90
    ]
    wt_va = [
        clean_text(r["text"], 280)
        for r in wt["validation"]
        if r["text"].strip() and not r["text"].strip().startswith("=") and len(r["text"].strip()) >= 100
    ]
    rng_w = np.random.default_rng(args.seed)
    ti = rng_w.choice(len(wt_tr), size=136, replace=False)
    wt_anchors = [wt_tr[int(i)] for i in ti[:120]]
    wt_neutral = [wt_tr[int(i)] for i in ti[120:136]]
    wt_val = [wt_va[int(i)] for i in rng_w.choice(len(wt_va), size=30, replace=False)]

    calib_prompts = [fmt_agnews(t) for t in calib_x]
    disj_prompts = [fmt_agnews(t) for t in disj_x]

    # 2. Load Donor (SmolLM2-135M-Instruct) and Recipient (GPT-2) inside gradient-blocked sandbox
    donor = TTLSandbox("HuggingFaceTB/SmolLM2-135M-Instruct")
    gpt2 = TTLSandbox("openai-community/gpt2")
    gpt2.save_snapshot("base")

    for sb in (donor, gpt2):
        try:
            with sb._no_backprop_guard():
                torch.tensor([1.0], requires_grad=True).backward()
            raise AssertionError("Autograd guard failed!")
        except GradientForbiddenError:
            pass
    print("[Guard] Verified: torch.Tensor.backward() physically blocked.\n")

    # 3. Extract donor states (L27) and fit donor-only linear probe
    t0 = time.perf_counter()
    H_A_wt = donor.collect_mlp_inputs(wt_anchors, [27], position="last")[27]
    H_A_task = donor.collect_mlp_inputs(calib_prompts, [27], position="last")[27]
    H_A_disj = donor.collect_mlp_inputs(disj_prompts, [27], position="last")[27]
    W_A, reg_a, cv_a = fit_cv_multiclass_ridge(H_A_task, calib_y, num_classes=4)
    print(f"[Donor SmolLM2-135M L27] 5-fold CV={cv_a:.1f}% (reg={reg_a}) in {time.perf_counter() - t0:.1f}s")

    # 4. Extract recipient states (L11), neutral prose activations, and quiet MLP units
    t0 = time.perf_counter()
    base_ppl = gpt2.compute_perplexity(wt_val)
    H_B_wt = gpt2.collect_mlp_inputs(wt_anchors, [11], position="last")[11]
    H_B_task = gpt2.collect_mlp_inputs(calib_prompts, [11], position="last")[11]
    H_B_disj = gpt2.collect_mlp_inputs(disj_prompts, [11], position="last")[11]
    X_neu_B = gpt2.collect_mlp_inputs(wt_neutral, [11], position="all")[11]
    quiet_9, _ = gpt2.find_quiet_mlp_units(wt_neutral, 11, k=9)
    print(f"[Recipient GPT-2 L11] Base WikiText-2 PPL={base_ppl:.3f} | 9 quiet units={quiet_9.tolist()} ({time.perf_counter() - t0:.1f}s)")

    # 5. Base & Label-Bias Removed (no weight edit)
    base_ev = evaluate_kway(gpt2, test_x, test_y, fmt_agnews, AGNEWS_CLASSES)
    cls_ids = [gpt2.tokenizer.encode(c, add_special_tokens=False)[0] for c in AGNEWS_CLASSES]
    calib_logits = np.stack([gpt2.next_token_logits(p)[cls_ids].numpy() for p in calib_prompts])
    prior = calib_logits.mean(axis=0)
    test_logits = np.stack([gpt2.next_token_logits(fmt_agnews(t))[cls_ids].numpy() for t in test_x])
    prior_rem_acc = 100.0 * float(((test_logits - prior).argmax(axis=1) == test_y).mean())

    # 6. Closed-form cross-architecture maps M (standard & disjoint) and pullbacks
    t0 = time.perf_counter()
    M_pub, _, _, r2_pub = fit_cross_arch_translator(np.vstack([H_B_wt, H_B_task]), np.vstack([H_A_wt, H_A_task]))
    M_disj, _, _, r2_disj = fit_cross_arch_translator(np.vstack([H_B_wt, H_B_disj]), np.vstack([H_A_wt, H_A_disj]))
    W_ttl = M_pub @ W_A
    W_ttl /= np.linalg.norm(W_ttl, axis=0, keepdims=True) + 1e-8
    W_disj = M_disj @ W_A
    W_disj /= np.linalg.norm(W_disj, axis=0, keepdims=True) + 1e-8
    W_oracle, _, _ = fit_cv_multiclass_ridge(H_B_task, calib_y, num_classes=4)
    W_rand = np.random.default_rng(81).standard_normal(W_ttl.shape).astype(np.float32)
    W_rand /= np.linalg.norm(W_rand, axis=0, keepdims=True) + 1e-8
    print(f"[Alignment] Translator 5-fold R^2={r2_pub:.4f} (disjoint={r2_disj:.4f}) solved in {time.perf_counter() - t0:.2f}s\n")

    print(f"{'Method':<28} | {'K-way (%)':>9} | {'Top-1 (%)':>9} | {'WT2 PPL':>8} | {'dPPL':>7} | {'Labels(B)':>9} | {'Weights':>9}")
    print("-" * 96)
    print(f"{'Base GPT-2':<28} | {base_ev['acc_kway']:9.1f} | {base_ev['acc_top1']:9.1f} | {base_ppl:8.3f} | {'+0.000':>7} | {0:9d} | {'0.0000%':>9}")
    print(f"{'Base, label bias removed':<28} | {prior_rem_acc:9.1f} | {0.0:9.1f} | {base_ppl:8.3f} | {'+0.000':>7} | {0:9d} | {'0.0000%':>9}")

    ttl_patch_tensors = None
    ttl_ref_logits = None
    for name, W_use, X_use, P_use, rec_lbls in [
        ("Random control (9u)", W_rand, H_B_task, calib_prompts, 0),
        ("TTL cross-arch (9u)", W_ttl, H_B_task, calib_prompts, 0),
        ("TTL disjoint prompts (9u)", W_disj, H_B_disj, disj_prompts, 0),
        ("Same-model oracle (9u)", W_oracle, H_B_task, calib_prompts, 80),
    ]:
        gpt2.restore_snapshot("base")
        ks, bs, vs, _ = build_multiclass_diff_kv_circuit(
            gpt2, W_use, X_use, X_neu_B, P_use, AGNEWS_CLASSES, target_mode_logit=10.5, target_cls_logit=7.0
        )
        gpt2.apply_mlp_kv_patch(11, quiet_9, ks, bs, vs, description=name)
        ev = evaluate_kway(gpt2, test_x, test_y, fmt_agnews, AGNEWS_CLASSES)
        ppl = gpt2.compute_perplexity(wt_val)
        dppl = ppl - base_ppl
        pct = f"{gpt2.stats.pct_weights_touched:.4f}%"
        print(f"{name:<28} | {ev['acc_kway']:9.1f} | {ev['acc_top1']:9.1f} | {ppl:8.3f} | {dppl:+7.3f} | {rec_lbls:9d} | {pct:>9}")
        if name == "TTL cross-arch (9u)":
            ttl_patch_tensors = (ks, bs, vs)
            ttl_ref_logits = gpt2.next_token_logits(fmt_agnews(test_x[0])).numpy()

    # 7. Verify portable .ttlpatch.npz round-trip
    with tempfile.TemporaryDirectory() as td:
        pfile = os.path.join(td, "ag_news_gpt2.ttlpatch.npz")
        ks, bs, vs = ttl_patch_tensors
        np.savez(pfile, layer=np.int32(11), neuron_indices=quiet_9, keys=ks, biases=bs, values=vs)
        kb = os.path.getsize(pfile) / 1024.0
        gpt2.restore_snapshot("base")
        with np.load(pfile) as loaded:  # Windows cannot delete the temp file while it is open
            gpt2.apply_mlp_kv_patch(
                int(loaded["layer"]), loaded["neuron_indices"], loaded["keys"], loaded["biases"], loaded["values"],
                description="reloaded_patch",
            )
        reloaded_logits = gpt2.next_token_logits(fmt_agnews(test_x[0])).numpy()
        max_diff = float(np.max(np.abs(ttl_ref_logits - reloaded_logits)))
        assert max_diff == 0.0, f"Patch round-trip mismatch: {max_diff}"
        print(f"\n[Patch I/O] Exported {kb:.1f} KB .ttlpatch.npz | Reload max logit diff = {max_diff:.1e} (bit-exact)")

    print(f"[Done] Total wall time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
