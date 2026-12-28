"""
Public Benchmark Suite — Transferless Transfer Learning (TTL) on Official HuggingFace Datasets.

Replaces handcrafted smoke-test sentences with standard academic benchmarks (zero overlap, seed=42):
  1. SST-2 (glue/sst2):              64 train calib (Donor A ONLY) | 200 official validation test
  2. AG-News (fancyzhx/ag_news):     80 train calib (Donor A ONLY) | 200 official test
  3. WikiText-2 (wikitext-2-raw-v1): 120 train generic anchors + 16 train neutral calib
                                     30 official validation paragraphs for real WikiText-2 PPL

Models (3 completely incompatible LLM families):
  - Donor A:      HuggingFaceTB/SmolLM2-135M-Instruct (Llama arch, 30L, d=576)
  - Recipient B1: openai-community/gpt2               (GPT-2 arch, 12L, d=768)
  - Recipient B2: EleutherAI/pythia-160m              (GPT-NeoX arch, 12L, d=768)

Strict Rules:
  - ZERO backpropagation inside TTLSandbox (.backward() physically blocked)
  - ZERO task labels ever shown to Recipient B1 (GPT-2) or Recipient B2 (Pythia-160M)
  - Compared head-to-head against Untouched Base, Random Subspace Control, Same-Model Oracle,
    and Fair Well-Tuned Rank-8 LoRA on GPT-2 (measuring accuracy, Top-1 50k, and real WikiText-2 PPL).
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM

from sandbox import GradientForbiddenError, SandboxStats, TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import LoRAConv1D, build_multiclass_diff_kv_circuit

# ==============================================================================
# 1. Official Dataset Loaders (Deterministic Stratified Sampling, Zero Leakage)
# ==============================================================================

SST2_CLASSES = [" negative", " positive"]
AGNEWS_CLASSES = [" world", " sports", " business", " science"]


def clean_text(s: str, max_chars: int = 200) -> str:
    s = re.sub(r"\s+", " ", s.replace("\\", " ")).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].strip()
    return s


def fmt_sst2(text: str) -> str:
    return f"Review: {text}\nSentiment:"


def fmt_agnews(text: str) -> str:
    return f"Article: {text}\nCategory:"


def stratified_sample(
    items: Sequence[Tuple[str, int]],
    num_classes: int,
    per_class: int,
    seed: int = 42,
) -> Tuple[List[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    by_cls: Dict[int, List[str]] = {c: [] for c in range(num_classes)}
    for txt, lbl in items:
        by_cls[int(lbl)].append(txt)
    texts, labels = [], []
    for c in range(num_classes):
        chosen_idx = rng.choice(len(by_cls[c]), size=per_class, replace=False)
        for i in chosen_idx:
            texts.append(by_cls[c][int(i)])
            labels.append(c)
    return texts, np.array(labels, dtype=np.int64)


def load_public_benchmarks() -> dict:
    print("[Datasets] Loading official glue/sst2, fancyzhx/ag_news, and Salesforce/wikitext...")

    # 1. SST-2
    sst2 = load_dataset("nyu-mll/glue", "sst2")
    sst2_train_raw = [(clean_text(x["sentence"], 180), x["label"]) for x in sst2["train"] if len(x["sentence"]) >= 25]
    sst2_val_raw = [(clean_text(x["sentence"], 180), x["label"]) for x in sst2["validation"] if len(x["sentence"]) >= 20]
    sst2_calib_x, sst2_calib_y = stratified_sample(sst2_train_raw, 2, per_class=32, seed=42)   # 64
    sst2_test_x, sst2_test_y = stratified_sample(sst2_val_raw, 2, per_class=100, seed=42)      # 200

    # 2. AG-News (labels: 0=World, 1=Sports, 2=Business, 3=Sci/Tech)
    ag = load_dataset("fancyzhx/ag_news")
    ag_train_raw = [(clean_text(x["text"], 180), x["label"]) for x in ag["train"] if len(x["text"]) >= 40]
    ag_test_raw = [(clean_text(x["text"], 180), x["label"]) for x in ag["test"] if len(x["text"]) >= 40]
    ag_calib_x, ag_calib_y = stratified_sample(ag_train_raw, 4, per_class=20, seed=42)         # 80
    ag_test_x, ag_test_y = stratified_sample(ag_test_raw, 4, per_class=50, seed=42)            # 200

    # 3. WikiText-2 (raw) — train for anchors & quiet-neuron calibration; validation for PPL!
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    def extract_wt_paragraphs(split, min_len=90, max_len=280):
        out = []
        for row in split:
            t = row["text"].strip()
            if not t or t.startswith("=") or len(t) < min_len:
                continue
            out.append(clean_text(t, max_len))
        return out

    wt_train_paras = extract_wt_paragraphs(wt["train"], min_len=90, max_len=220)
    wt_val_paras = extract_wt_paragraphs(wt["validation"], min_len=100, max_len=280)

    rng = np.random.default_rng(42)
    tr_idx = rng.choice(len(wt_train_paras), size=136, replace=False)
    wt_anchors = [wt_train_paras[int(i)] for i in tr_idx[:120]]
    wt_neutral_calib = [wt_train_paras[int(i)] for i in tr_idx[120:136]]

    va_idx = rng.choice(len(wt_val_paras), size=30, replace=False)
    wt_val_ppl = [wt_val_paras[int(i)] for i in va_idx]

    print(f"  SST-2:      calib={len(sst2_calib_x)} (train), test={len(sst2_test_x)} (official val)")
    print(f"  AG-News:    calib={len(ag_calib_x)} (train), test={len(ag_test_x)} (official test)")
    print(f"  WikiText-2: anchors={len(wt_anchors)} (train), neutral_calib={len(wt_neutral_calib)} (train), ppl_eval={len(wt_val_ppl)} (official val)")

    return {
        "sst2": {
            "calib_x": sst2_calib_x, "calib_y": sst2_calib_y,
            "test_x": sst2_test_x, "test_y": sst2_test_y,
            "classes": SST2_CLASSES, "fmt": fmt_sst2,
        },
        "ag_news": {
            "calib_x": ag_calib_x, "calib_y": ag_calib_y,
            "test_x": ag_test_x, "test_y": ag_test_y,
            "classes": AGNEWS_CLASSES, "fmt": fmt_agnews,
        },
        "wikitext": {
            "anchors": wt_anchors,
            "neutral_calib": wt_neutral_calib,
            "val_ppl": wt_val_ppl,
        },
    }


# ==============================================================================
# 2. Evaluation & Donor-Only Closed-Form CV Ridge Readout (0 Gradients)
# ==============================================================================

def evaluate_kway(
    sandbox: TTLSandbox,
    texts: Sequence[str],
    labels: np.ndarray,
    formatter,
    class_tokens: Sequence[str],
) -> dict:
    tok = sandbox.tokenizer
    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in class_tokens]
    correct_k = 0
    correct_top1 = 0
    n = len(texts)
    for txt, y in zip(texts, labels):
        logits = sandbox.next_token_logits(formatter(txt))
        cls_logits = [float(logits[cid].item()) for cid in cls_ids]
        if int(np.argmax(cls_logits)) == int(y):
            correct_k += 1
        if int(torch.argmax(logits).item()) == cls_ids[int(y)]:
            correct_top1 += 1
    return {
        "acc_kway": round(100.0 * correct_k / n, 1),
        "acc_top1": round(100.0 * correct_top1 / n, 1),
    }


def fit_cv_multiclass_ridge(
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    regs: Sequence[float] = (1.0, 5.0, 15.0, 50.0, 150.0),
) -> Tuple[np.ndarray, float, float]:
    """Closed-form 5-fold CV multi-class ridge classifier (ZERO gradients!)."""
    N, d = X.shape
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    Y = np.zeros((N, num_classes), dtype=np.float64)
    for i, yi in enumerate(y):
        Y[i, int(yi)] = 1.0
    Y -= Y.mean(axis=0, keepdims=True)

    idx = np.arange(N)
    best_reg, best_acc = regs[0], -1.0
    for reg in regs:
        hits = 0
        for f in range(5):
            va = (idx % 5) == f
            tr = ~va
            Xtr, Ytr = Xc[tr], Y[tr]
            K_m = Xtr @ Xtr.T + reg * np.eye(len(Xtr))
            W_f = Xtr.T @ np.linalg.solve(K_m, Ytr)
            preds = np.argmax(Xc[va] @ W_f, axis=1)
            hits += int(np.sum(preds == y[va]))
        acc = 100.0 * hits / N
        if acc > best_acc:
            best_acc = acc
            best_reg = reg

    K_all = Xc @ Xc.T + best_reg * np.eye(N)
    W = Xc.T @ np.linalg.solve(K_all, Y)
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)
    return W.astype(np.float32), best_reg, round(best_acc, 1)


# ==============================================================================
# 3. Fair Well-Tuned Rank-8 LoRA Baseline on GPT-2
# ==============================================================================

def run_lora_baseline(
    model_name: str,
    tokenizer,
    calib_x: Sequence[str],
    calib_y: np.ndarray,
    test_x: Sequence[str],
    test_y: np.ndarray,
    formatter,
    class_tokens: Sequence[str],
    wt_val_ppl: Sequence[str],
    rank: int = 8,
    epochs: int = 8,
    lr: float = 3e-4,
) -> dict:
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)
    for l in [10, 11]:
        mlp = model.transformer.h[l].mlp
        mlp.c_fc = LoRAConv1D(mlp.c_fc, r=rank, alpha=2.0 * rank)
        mlp.c_proj = LoRAConv1D(mlp.c_proj, r=rank, alpha=2.0 * rank)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    total_params = sum(p.numel() for p in model.parameters())

    cls_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in class_tokens]
    train_items = [(formatter(txt), cls_ids[int(y)]) for txt, y in zip(calib_x, calib_y)]

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_items))

    model.train()
    rng = np.random.default_rng(42)
    t0 = time.time()
    backward_passes = 0
    for _ep in range(epochs):
        for idx in rng.permutation(len(train_items)):
            prompt, target_id = train_items[int(idx)]
            optimizer.zero_grad()
            enc = tokenizer(prompt, return_tensors="pt")
            logits = model(**enc).logits[0, -1, :]
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_id]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            backward_passes += 1
    train_time = time.time() - t0

    model.eval()
    eval_sb = copy.copy(TTLSandbox.__new__(TTLSandbox))
    eval_sb.model = model
    eval_sb.tokenizer = tokenizer
    eval_sb.device = "cpu"
    eval_sb.stats = SandboxStats(total_params=total_params)

    ev = evaluate_kway(eval_sb, test_x, test_y, formatter, class_tokens)
    ppl = eval_sb.compute_perplexity(wt_val_ppl)
    return {
        "eval": ev,
        "wikitext2_ppl": round(ppl, 4),
        "backward_passes": backward_passes,
        "trainable_params": trainable_count,
        "pct_weights": round(100.0 * trainable_count / total_params, 4),
        "train_time_s": round(train_time, 1),
    }


# ==============================================================================
# 4. Main Benchmark Runner
# ==============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["all", "sst2", "ag_news"], default="all")
    args = parser.parse_args()

    t_start = time.time()
    data = load_public_benchmarks()

    donor_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    gpt2_name = "openai-community/gpt2"
    pythia_name = "EleutherAI/pythia-160m"

    print("\n" + "=" * 106)
    print(f"PUBLIC BENCHMARK SUITE (task={args.task}): SST-2 (200 Val) + AG-NEWS (200 Test) + WIKITEXT-2 (30 Val PPL)")
    print("  Donor A:      SmolLM2-135M-Instruct (Llama, 30L, d=576)")
    print("  Recipients:   GPT-2 (12L, d=768) & Pythia-160M (GPT-NeoX, 12L, d=768)")
    print("  Strict Rules: 0 Gradients | 0 Labels ever shown to GPT-2 or Pythia-160M")
    print("=" * 106)

    donor = TTLSandbox(donor_name)
    gpt2 = TTLSandbox(gpt2_name)
    pythia = TTLSandbox(pythia_name)

    for sb in (donor, gpt2, pythia):
        try:
            with sb._no_backprop_guard():
                torch.tensor([1.0], requires_grad=True).backward()
            raise AssertionError("Guard failed!")
        except GradientForbiddenError:
            pass
    print("[Sandbox Guard] Verified: .backward() physically BLOCKED on all 3 model families.\n")

    wt_anchors = data["wikitext"]["anchors"]
    wt_neu_calib = data["wikitext"]["neutral_calib"]
    wt_val_ppl = data["wikitext"]["val_ppl"]

    donor_layer = 27  # fixed in advance: Smoke Test B's best layer by unsupervised R^2 on generic sentences
    H_A_wt = donor.collect_mlp_inputs(wt_anchors, [donor_layer], position="last")[donor_layer]

    # Precompute base WikiText-2 PPL, neutral activations, and quiet neurons for both recipients
    rec_meta = {}
    for key, sb in [("gpt2", gpt2), ("pythia", pythia)]:
        rec_l = sb.num_layers - 1
        base_ppl = sb.compute_perplexity(wt_val_ppl)
        H_B_wt = sb.collect_mlp_inputs(wt_anchors, [rec_l], position="last")[rec_l]
        X_neu_B = sb.collect_mlp_inputs(wt_neu_calib, [rec_l], position="all")[rec_l]
        quiet_9, _ = sb.find_quiet_mlp_units(wt_neu_calib, rec_l, k=9)
        rec_meta[key] = {
            "sb": sb, "layer": rec_l, "base_ppl": base_ppl,
            "H_B_wt": H_B_wt, "X_neu_B": X_neu_B, "quiet_9": quiet_9,
        }
        print(f"Base {key:<8} | Official WikiText-2 Val PPL = {base_ppl:.3f} | Quiet units L{rec_l}: {quiet_9[:5].tolist()}...")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "benchmark_public_results.json")
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            all_results = json.load(f)
    else:
        all_results = {
            "experiment": "Public Benchmark Suite — SST-2 (200) + AG-News (200) + WikiText-2 (30 Val PPL)",
            "models": {"donor": donor_name, "gpt2": gpt2_name, "pythia": pythia_name},
            "benchmarks": {},
        }
    all_results["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    all_results["base_wikitext2_ppl"] = {k: round(v["base_ppl"], 4) for k, v in rec_meta.items()}

    tasks_to_run = [
        ("sst2", "SST-2 (2-Class Real Movie Reviews, N_test=200)"),
        ("ag_news", "AG-News (4-Class Real News Articles, N_test=200)"),
    ]
    if args.task != "all":
        tasks_to_run = [t for t in tasks_to_run if t[0] == args.task]

    for task_key, task_title in tasks_to_run:
        td = data[task_key]
        K = len(td["classes"])
        n_neurons = 2 * K + 1
        calib_prompts = [td["fmt"](t) for t in td["calib_x"]]

        print("\n" + "=" * 106)
        print(f"BENCHMARK: {task_title} | K={K} classes | {n_neurons} quiet neurons")
        print("=" * 106)

        donor_ev = evaluate_kway(donor, td["test_x"], td["test_y"], td["fmt"], td["classes"])
        H_A_task = donor.collect_mlp_inputs(calib_prompts, [donor_layer], position="last")[donor_layer]
        W_A, reg_a, cv_acc_a = fit_cv_multiclass_ridge(H_A_task, td["calib_y"], K)
        print(f"Donor  SmolLM2-135M (d=576) | K-Way={donor_ev['acc_kway']:5.1f}% Top1={donor_ev['acc_top1']:5.1f}% | Donor L{donor_layer} CV={cv_acc_a}% (reg={reg_a})")

        task_out = {
            "num_classes": K,
            "n_calib_donor": len(td["calib_x"]),
            "n_test": len(td["test_x"]),
            "donor_smollm2": {**donor_ev, "donor_cv_acc": cv_acc_a, "donor_reg": reg_a},
            "recipients": {},
        }

        for rec_key in ["gpt2", "pythia"]:
            rm = rec_meta[rec_key]
            sb: TTLSandbox = rm["sb"]
            rec_l = rm["layer"]
            base_ppl = rm["base_ppl"]
            sb.restore_snapshot("base")

            base_ev = evaluate_kway(sb, td["test_x"], td["test_y"], td["fmt"], td["classes"])
            H_B_task = sb.collect_mlp_inputs(calib_prompts, [rec_l], position="last")[rec_l]

            H_A_align = np.vstack([H_A_wt, H_A_task])
            H_B_align = np.vstack([rm["H_B_wt"], H_B_task])
            M_B2A, reg_u, cv_cos, cv_r2 = fit_cross_arch_translator(H_B_align, H_A_align)

            W_B_trans = M_B2A @ W_A
            W_B_trans = W_B_trans / (np.linalg.norm(W_B_trans, axis=0, keepdims=True) + 1e-8)

            W_B_oracle, _, _ = fit_cv_multiclass_ridge(H_B_task, td["calib_y"], K)
            per_cls_cos = [round(float(np.dot(W_B_trans[:, c], W_B_oracle[:, c])), 4) for c in range(K)]

            rng = np.random.default_rng(77 + K)
            W_rand = rng.standard_normal(W_B_trans.shape).astype(np.float32)
            W_rand /= np.linalg.norm(W_rand, axis=0, keepdims=True)

            print(f"\n--- {rec_key.upper()} ({sb.arch_family}, d={sb.hidden_size}) | Base: K-Way={base_ev['acc_kway']:5.1f}% Top1={base_ev['acc_top1']:5.1f}% | "
                  f"Unsup CV cos={cv_cos:.4f} R^2={cv_r2:.4f} | Subspace cos vs oracle={np.mean(per_cls_cos):+.4f} ---")

            rec_res = {
                "base": {**base_ev, "wikitext2_ppl": round(base_ppl, 4), "ppl_delta": 0.0},
                "unsup_cv_cos": round(cv_cos, 4),
                "unsup_cv_r2": round(cv_r2, 4),
                "per_class_cos_vs_oracle": per_cls_cos,
            }

            for mode_name, W_use in [
                ("random_control", W_rand),
                ("ttl_cross_arch", W_B_trans),
                ("ttl_same_model_oracle", W_B_oracle),
            ]:
                sb.restore_snapshot("base")
                ks, bs, vs, diag = build_multiclass_diff_kv_circuit(
                    sb, W_use, H_B_task, rm["X_neu_B"], calib_prompts, td["classes"],
                    target_mode_logit=10.5, target_cls_logit=7.0,
                )
                edit_rec = sb.apply_mlp_kv_patch(
                    rec_l, rm["quiet_9"][:n_neurons], ks, bs, vs, description=f"{task_key} {rec_key} {mode_name}"
                )
                ev = evaluate_kway(sb, td["test_x"], td["test_y"], td["fmt"], td["classes"])
                ppl = sb.compute_perplexity(wt_val_ppl)
                ppl_d = round(ppl - base_ppl, 4)
                print(f"  {mode_name:<22} | K-Way={ev['acc_kway']:5.1f}% Top1(50k)={ev['acc_top1']:5.1f}% | "
                      f"WikiText-2 PPL={ppl:6.3f} ({ppl_d:+.3f}) | weights={edit_rec.weights_touched:,} ({sb.stats.pct_weights_touched:.5f}%)")
                rec_res[mode_name] = {
                    "eval": ev,
                    "wikitext2_ppl": round(ppl, 4),
                    "ppl_delta": ppl_d,
                    "weights_touched": edit_rec.weights_touched,
                    "pct_weights": round(sb.stats.pct_weights_touched, 5),
                }
            task_out["recipients"][rec_key] = rec_res

        print(f"\n--- Running Fair Rank-8 LoRA Baseline on GPT-2 ({task_key}, {len(td['calib_x'])} labels) ---")
        lora_res = run_lora_baseline(
            gpt2_name, gpt2.tokenizer,
            td["calib_x"], td["calib_y"], td["test_x"], td["test_y"],
            td["fmt"], td["classes"], wt_val_ppl,
            rank=8, epochs=8, lr=3e-4,
        )
        lora_ppl_d = round(lora_res["wikitext2_ppl"] - rec_meta["gpt2"]["base_ppl"], 4)
        print(f"  LoRA (r=8, {len(td['calib_x'])} labels)  | K-Way={lora_res['eval']['acc_kway']:5.1f}% Top1(50k)={lora_res['eval']['acc_top1']:5.1f}% | "
              f"WikiText-2 PPL={lora_res['wikitext2_ppl']:6.3f} ({lora_ppl_d:+.3f}) | backprop={lora_res['backward_passes']} | "
              f"weights={lora_res['trainable_params']:,} ({lora_res['pct_weights']:.4f}%) | time={lora_res['train_time_s']}s")
        task_out["lora_gpt2"] = {**lora_res, "ppl_delta": lora_ppl_d}
        all_results["benchmarks"][task_key] = task_out

        # Incremental save after every benchmark!
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved incremental results for {task_key} to {out_path}")

    wall_s = round(time.time() - t_start, 1)
    print(f"\nCompleted task={args.task} in {wall_s}s")


if __name__ == "__main__":
    main()
