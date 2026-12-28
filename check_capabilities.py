"""
Capability Preservation & Adversarial Forgetting Suite (check_capabilities.py).

Tests whether TTL Cross-Architecture Weight Editing ("SmolLM2-135M -> GPT-2" on AG-News,
9 quiet neurons = 0.011% weights, 0 gradients, 0 labels on GPT-2) preserves ALL OTHER
unrelated capabilities — compared head-to-head against Untouched Base GPT-2 and
Well-Tuned Rank-8 LoRA trained on the exact same AG-News task!

6 Unrelated Capabilities Tested:
  1. Commonsense Reasoning — Official HellaSwag Validation (100 4-way problems)
  2. Language Modeling     — Official WikiText-2 Validation Perplexity (30 paragraphs)
  3. Factual World Knowledge — 25 zero-shot factual completions (top-1 & log-prob)
  4. Python Code Modeling  — 20 realistic Python snippets (incl. colon-ended lines!) PPL
  5. Adversarial Colon-Ended Non-Target Prompts — 20 prompts ending in "\nAnswer:",
     "\nSummary:", "\nResult:", "\nTranslation:", "def ...:"
     Measures: (a) KL(Base || Edited), (b) Top-1 agreement with Base, (c) TTL neuron false-trigger rate!
  6. Target Task Sanity Check — Official AG-News (200 test articles)
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM

from benchmark_public import (
    AGNEWS_CLASSES,
    evaluate_kway,
    fit_cv_multiclass_ridge,
    load_public_benchmarks,
)
from sandbox import SandboxStats, TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import LoRAConv1D, build_multiclass_diff_kv_circuit

# ==============================================================================
# 1. Unrelated Capability Datasets
# ==============================================================================

FACTUAL_COMPLETIONS: List[Tuple[str, str]] = [
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of England is", " London"),
    ("The capital of Russia is", " Moscow"),
    ("The capital of China is", " Beijing"),
    ("The capital of Egypt is", " Cairo"),
    ("The capital of Canada is", " Ottawa"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The planet closest to the Sun is", " Mercury"),
    ("Water freezes at zero degrees", " Celsius"),
    ("Humans breathe in oxygen and exhale carbon", " dioxide"),
    ("The chemical symbol for gold is", " Au"),
    ("The Mona Lisa was painted by Leonardo da", " Vinci"),
    ("William Shakespeare was born in", " England"),
    ("The Pacific is the largest", " ocean"),
    ("Mount Everest is the highest mountain in the", " world"),
    ("Albert Einstein developed the theory of", " relativity"),
    ("A triangle has three", " sides"),
    ("There are twelve months in a", " year"),
    ("There are seven days in a", " week"),
    ("There are sixty minutes in an", " hour"),
    ("The Great Wall is located in", " China"),
]

PYTHON_CODE_SNIPPETS: List[str] = [
    "def add_numbers(a, b):\n    return a + b\n",
    "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n",
    "for i in range(10):\n    if i % 2 == 0:\n        print(i)\n",
    "class Rectangle:\n    def __init__(self, width, height):\n        self.width = width\n        self.height = height\n",
    "def reverse_string(text):\n    return text[::-1]\n",
    "numbers = [1, 2, 3, 4, 5]\nsquares = [x * x for x in numbers]\n",
    "try:\n    value = int('42')\nexcept ValueError:\n    value = 0\n",
    "def is_palindrome(word):\n    cleaned = word.lower().strip()\n    return cleaned == cleaned[::-1]\n",
    "counts = {}\nfor item in ['a', 'b', 'a']:\n    counts[item] = counts.get(item, 0) + 1\n",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n",
    "import math\nradius = 5.0\narea = math.pi * radius ** 2\n",
    "def flatten(nested):\n    result = []\n    for sub in nested:\n        result.extend(sub)\n    return result\n",
    "with open('data.txt', 'r') as f:\n    lines = [line.strip() for line in f]\n",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "def clamp(x, low, high):\n    return max(low, min(high, x))\n",
    "pairs = [(1, 'one'), (2, 'two'), (3, 'three')]\nlookup = dict(pairs)\n",
    "def mean(values):\n    if not values:\n        return 0.0\n    return sum(values) / len(values)\n",
    "def greet(name='world'):\n    return f'Hello, {name}!'\n",
    "matrix = [[0] * 3 for _ in range(3)]\nfor r in range(3):\n    matrix[r][r] = 1\n",
    "def filter_positive(nums):\n    return [n for n in nums if n > 0]\n",
]

# Adversarial non-target prompts that ALSO end with a colon ":" (tests gate specificity!)
ADVERSARIAL_COLON_PROMPTS: List[str] = [
    "Question: What is the capital of France?\nAnswer:",
    "Question: How many continents are there?\nAnswer:",
    "English: Good morning\nFrench:",
    "English: Thank you very much\nSpanish:",
    "Passage: The train departed late due to heavy snow.\nSummary:",
    "Problem: 12 + 15\nResult:",
    "Country: Japan\nCapital:",
    "Author: George Orwell\nBook:",
    "Movie: Inception\nDirector:",
    "City: New York\nState:",
    "def compute_sum(a, b):",
    "if user_is_logged_in:",
    "for index, value in enumerate(items):",
    "Note: Please remember to bring your passport.\nReminder:",
    "Recipe: Boil water, add pasta, cook for eight minutes.\nStep 1:",
    "Error: Connection timed out after thirty seconds.\nCause:",
    "Word: happy\nAntonym:",
    "Animal: dolphin\nHabitat:",
    "Title: The Art of War\nTopic:",
    "Headline: Local library opens new reading wing.\nSummary:",
]


# ==============================================================================
# 2. Evaluation Functions
# ==============================================================================

def load_hellaswag_sample(n: int = 100, seed: int = 42) -> List[dict]:
    ds = load_dataset("Rowan/hellaswag", split="validation")
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(ds), size=n, replace=False)
    items = []
    for i in idxs:
        row = ds[int(i)]
        items.append({
            "ctx": row["ctx"],
            "endings": row["endings"],
            "label": int(row["label"]),
        })
    return items


def evaluate_hellaswag(sb: TTLSandbox, items: Sequence[dict]) -> float:
    """Official length-normalized log-likelihood accuracy on HellaSwag 4-way completions."""
    tok = sb.tokenizer
    correct = 0
    with sb._no_backprop_guard():
        for it in items:
            ctx = it["ctx"]
            ctx_ids = tok.encode(ctx, add_special_tokens=False)
            scores = []
            for ending in it["endings"]:
                full_text = ctx + " " + ending
                enc = tok(full_text, return_tensors="pt").to(sb.device)
                input_ids = enc["input_ids"]
                logits = sb.model(input_ids=input_ids).logits[0]  # (T, V)
                log_probs = F.log_softmax(logits[:-1], dim=-1)
                targets = input_ids[0, 1:]
                # Score only the ending tokens
                start = max(0, len(ctx_ids) - 1)
                end_lp = log_probs[start:].gather(1, targets[start:].unsqueeze(1)).squeeze(1)
                scores.append(float(end_lp.mean().item()))
                sb.stats.forward_passes += 1
            if int(np.argmax(scores)) == it["label"]:
                correct += 1
    return round(100.0 * correct / len(items), 1)


def evaluate_factual(sb: TTLSandbox, pairs: Sequence[Tuple[str, str]]) -> dict:
    tok = sb.tokenizer
    hits = 0
    logps = []
    for prompt, ans in pairs:
        ans_id = tok.encode(ans, add_special_tokens=False)[0]
        logits = sb.next_token_logits(prompt)
        lp = F.log_softmax(logits, dim=-1)
        logps.append(float(lp[ans_id].item()))
        if int(torch.argmax(logits).item()) == ans_id:
            hits += 1
    return {
        "top1_acc": round(100.0 * hits / len(pairs), 1),
        "mean_logp": round(float(np.mean(logps)), 3),
    }


def evaluate_distribution_drift(
    base_logits_list: Sequence[torch.Tensor],
    edited_sb: TTLSandbox,
    prompts: Sequence[str],
    check_ttl_units: Tuple[int, Sequence[int]] | None = None,
) -> dict:
    """
    Compare edited model's next-token probability distribution vs. Base GPT-2 on
    adversarial colon-ended non-target prompts:
      - mean_kl: mean KL(P_base || P_edited) in nats (0.000 = identical!)
      - top1_agree: % of prompts where top-1 predicted token is identical to Base GPT-2
      - false_trigger_pct: % of prompts where ANY edited TTL neuron had pre-activation z > 0
    """
    kls = []
    agree = 0
    false_triggers = 0

    max_zs = []
    hook_handle = None
    if check_ttl_units is not None:
        layer, unit_idxs = check_ttl_units
        mlp = edited_sb.get_mlp_module(layer)
        unit_idxs_t = list(unit_idxs)

        def _hook(_m, inputs, _out):
            x = inputs[0].detach()  # (1, T, d)
            z = mlp.c_fc(x)[0, -1, unit_idxs_t]
            max_zs.append(float(z.max().item()))

        hook_handle = mlp.register_forward_hook(_hook)

    try:
        for base_lg, prompt in zip(base_logits_list, prompts):
            ed_lg = edited_sb.next_token_logits(prompt)
            p_base = F.softmax(base_lg, dim=-1)
            log_p_base = F.log_softmax(base_lg, dim=-1)
            log_p_ed = F.log_softmax(ed_lg, dim=-1)
            kl = float(torch.sum(p_base * (log_p_base - log_p_ed)).item())
            kls.append(max(0.0, kl))
            if int(torch.argmax(base_lg).item()) == int(torch.argmax(ed_lg).item()):
                agree += 1
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    if max_zs:
        false_triggers = sum(1 for z in max_zs if z > 0.0)

    out = {
        "mean_kl": round(float(np.mean(kls)), 5),
        "max_kl": round(float(np.max(kls)), 5),
        "top1_agree_pct": round(100.0 * agree / len(prompts), 1),
    }
    if max_zs:
        out["false_trigger_pct"] = round(100.0 * false_triggers / len(prompts), 1)
        out["max_neuron_preact_z"] = round(float(max(max_zs)), 2)
    return out


# ==============================================================================
# 3. Train Rank-8 LoRA Model on AG-News (returns wrapped sandbox for capability eval)
# ==============================================================================

def build_lora_agnews_sandbox(gpt2_name: str, tokenizer, ag_data: dict) -> Tuple[TTLSandbox, dict]:
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(gpt2_name, dtype=torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)
    for l in [10, 11]:
        mlp = model.transformer.h[l].mlp
        mlp.c_fc = LoRAConv1D(mlp.c_fc, r=8, alpha=16.0)
        mlp.c_proj = LoRAConv1D(mlp.c_proj, r=8, alpha=16.0)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    cls_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in AGNEWS_CLASSES]
    train_items = [(ag_data["fmt"](txt), cls_ids[int(y)]) for txt, y in zip(ag_data["calib_x"], ag_data["calib_y"])]

    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8 * len(train_items))

    model.train()
    rng = np.random.default_rng(42)
    for _ep in range(8):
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

    model.eval()
    sb = copy.copy(TTLSandbox.__new__(TTLSandbox))
    sb.model = model
    sb.tokenizer = tokenizer
    sb.device = "cpu"
    sb.stats = SandboxStats(total_params=total_params)
    return sb, {"trainable_params": sum(p.numel() for p in trainable), "backward_passes": 8 * len(train_items)}


# ==============================================================================
# 4. Main Capability Preservation Suite
# ==============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "ttl", "lora"], default="all")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 108)
    print(f"CAPABILITY PRESERVATION & ADVERSARIAL FORGETTING CHECK (mode={args.mode})")
    print("  Task Installed: Official AG-News 4-Class (SmolLM2-135M d=576 -> GPT-2 d=768, 9 neurons, 0 grads, 0 labels)")
    print("=" * 108)

    data = load_public_benchmarks()
    ag = data["ag_news"]
    wt = data["wikitext"]
    hellaswag_items = load_hellaswag_sample(n=100, seed=42)
    print("Loaded 100 official HellaSwag validation items, 25 factual completions, 20 Python snippets, 20 adversarial colon prompts.\n")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "capability_preservation_results.json")
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            payload = json.load(f)
    else:
        payload = {
            "experiment": "6-Capability Preservation & Adversarial Forgetting Check (Base vs TTL vs Rank-8 LoRA on GPT-2)",
            "results": {},
        }
    payload["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    gpt2 = TTLSandbox("openai-community/gpt2")
    base_colon_logits = [gpt2.next_token_logits(p) for p in ADVERSARIAL_COLON_PROMPTS]

    if args.mode in ("all", "ttl"):
        donor = TTLSandbox("HuggingFaceTB/SmolLM2-135M-Instruct")

        print("--- [1/4] Measuring Untouched Base GPT-2 across all 6 capabilities ---")
        base_ag = evaluate_kway(gpt2, ag["test_x"], ag["test_y"], ag["fmt"], ag["classes"])
        base_wt = gpt2.compute_perplexity(wt["val_ppl"])
        base_hs = evaluate_hellaswag(gpt2, hellaswag_items)
        base_fact = evaluate_factual(gpt2, FACTUAL_COMPLETIONS)
        base_code_ppl = gpt2.compute_perplexity(PYTHON_CODE_SNIPPETS)
        print(f"Base GPT-2 | AG-News={base_ag['acc_kway']:5.1f}% (Top1={base_ag['acc_top1']:5.1f}%) | "
              f"HellaSwag={base_hs:5.1f}% | Facts={base_fact['top1_acc']:5.1f}% (lp={base_fact['mean_logp']:.2f}) | "
              f"Code PPL={base_code_ppl:5.2f} | WT2 PPL={base_wt:5.2f}")
        payload["results"]["base_gpt2"] = {
            "ag_news": base_ag, "hellaswag_100": base_hs, "factual_25": base_fact,
            "python_code_ppl": round(base_code_ppl, 4), "wikitext2_ppl": round(base_wt, 4),
        }

        print("\n--- [2/4] Building TTL Cross-Arch Transplant (Standard WikiText-2 Gate) ---")
        donor_layer, rec_layer = 27, 11
        calib_prompts = [ag["fmt"](t) for t in ag["calib_x"]]

        H_A_wt = donor.collect_mlp_inputs(wt["anchors"], [donor_layer], position="last")[donor_layer]
        H_A_ag = donor.collect_mlp_inputs(calib_prompts, [donor_layer], position="last")[donor_layer]
        W_A, _, _ = fit_cv_multiclass_ridge(H_A_ag, ag["calib_y"], 4)

        H_B_wt = gpt2.collect_mlp_inputs(wt["anchors"], [rec_layer], position="last")[rec_layer]
        H_B_ag = gpt2.collect_mlp_inputs(calib_prompts, [rec_layer], position="last")[rec_layer]
        X_neu_B = gpt2.collect_mlp_inputs(wt["neutral_calib"], [rec_layer], position="all")[rec_layer]
        quiet_9, _ = gpt2.find_quiet_mlp_units(wt["neutral_calib"], rec_layer, k=9)

        M_B2A, _, _, _ = fit_cross_arch_translator(np.vstack([H_B_wt, H_B_ag]), np.vstack([H_A_wt, H_A_ag]))
        W_B_trans = M_B2A @ W_A
        W_B_trans /= (np.linalg.norm(W_B_trans, axis=0, keepdims=True) + 1e-8)

        gpt2.restore_snapshot("base")
        ks, bs, vs, diag_std = build_multiclass_diff_kv_circuit(
            gpt2, W_B_trans, H_B_ag, X_neu_B, calib_prompts, ag["classes"],
            target_mode_logit=10.5, target_cls_logit=7.0,
        )
        gpt2.apply_mlp_kv_patch(rec_layer, quiet_9, ks, bs, vs, description="TTL Standard Gate")

        ttl_ag = evaluate_kway(gpt2, ag["test_x"], ag["test_y"], ag["fmt"], ag["classes"])
        ttl_wt = gpt2.compute_perplexity(wt["val_ppl"])
        ttl_hs = evaluate_hellaswag(gpt2, hellaswag_items)
        ttl_fact = evaluate_factual(gpt2, FACTUAL_COMPLETIONS)
        ttl_code_ppl = gpt2.compute_perplexity(PYTHON_CODE_SNIPPETS)
        ttl_colon = evaluate_distribution_drift(base_colon_logits, gpt2, ADVERSARIAL_COLON_PROMPTS, check_ttl_units=(rec_layer, quiet_9))
        print(f"TTL (Std)  | AG-News={ttl_ag['acc_kway']:5.1f}% (Top1={ttl_ag['acc_top1']:5.1f}%) | "
              f"HellaSwag={ttl_hs:5.1f}% | Facts={ttl_fact['top1_acc']:5.1f}% (lp={ttl_fact['mean_logp']:.2f}) | "
              f"Code PPL={ttl_code_ppl:5.2f} | WT2 PPL={ttl_wt:5.2f} | "
              f"Adv-Colon: KL={ttl_colon['mean_kl']:.5f}, Agree={ttl_colon['top1_agree_pct']}%, FalseTrig={ttl_colon['false_trigger_pct']}%")
        payload["results"]["ttl_cross_arch_std_gate"] = {
            "ag_news": ttl_ag, "hellaswag_100": ttl_hs, "factual_25": ttl_fact,
            "python_code_ppl": round(ttl_code_ppl, 4), "wikitext2_ppl": round(ttl_wt, 4),
            "adversarial_colon": ttl_colon, "diag": diag_std,
        }

        print("\n--- [3/4] Testing Hardened-Gate TTL (adding 10 generic unlabeled non-target colon distractors) ---")
        generic_colon_distractors = [
            "Input: Hello world\nOutput:", "Name: Alice\nRole:", "def helper(x):", "while running:",
            "Date: Monday\nLocation:", "Text: The sky is blue.\nNotes:", "Item: Apple\nColor:",
            "User: Hi there\nBot:", "Step 1: Open the box.\nStep 2:", "Key: value\nNext:",
        ]
        X_dist_B = gpt2.collect_mlp_inputs(generic_colon_distractors, [rec_layer], position="all")[rec_layer]
        X_dist_last_B = gpt2.collect_mlp_inputs(generic_colon_distractors, [rec_layer], position="last")[rec_layer]
        X_neu_hard = np.vstack([X_neu_B, X_dist_B, X_dist_last_B])

        gpt2.restore_snapshot("base")
        ks_h, bs_h, vs_h, diag_hard = build_multiclass_diff_kv_circuit(
            gpt2, W_B_trans, H_B_ag, X_neu_hard, calib_prompts, ag["classes"],
            target_mode_logit=10.5, target_cls_logit=7.0,
        )
        gpt2.apply_mlp_kv_patch(rec_layer, quiet_9, ks_h, bs_h, vs_h, description="TTL Hardened Gate")

        ttlh_ag = evaluate_kway(gpt2, ag["test_x"], ag["test_y"], ag["fmt"], ag["classes"])
        ttlh_wt = gpt2.compute_perplexity(wt["val_ppl"])
        ttlh_hs = evaluate_hellaswag(gpt2, hellaswag_items)
        ttlh_fact = evaluate_factual(gpt2, FACTUAL_COMPLETIONS)
        ttlh_code_ppl = gpt2.compute_perplexity(PYTHON_CODE_SNIPPETS)
        ttlh_colon = evaluate_distribution_drift(base_colon_logits, gpt2, ADVERSARIAL_COLON_PROMPTS, check_ttl_units=(rec_layer, quiet_9))
        print(f"TTL (Hard) | AG-News={ttlh_ag['acc_kway']:5.1f}% (Top1={ttlh_ag['acc_top1']:5.1f}%) | "
              f"HellaSwag={ttlh_hs:5.1f}% | Facts={ttlh_fact['top1_acc']:5.1f}% (lp={ttlh_fact['mean_logp']:.2f}) | "
              f"Code PPL={ttlh_code_ppl:5.2f} | WT2 PPL={ttlh_wt:5.2f} | "
              f"Adv-Colon: KL={ttlh_colon['mean_kl']:.5f}, Agree={ttlh_colon['top1_agree_pct']}%, FalseTrig={ttlh_colon['false_trigger_pct']}%")
        payload["results"]["ttl_cross_arch_hardened_gate"] = {
            "ag_news": ttlh_ag, "hellaswag_100": ttlh_hs, "factual_25": ttlh_fact,
            "python_code_ppl": round(ttlh_code_ppl, 4), "wikitext2_ppl": round(ttlh_wt, 4),
            "adversarial_colon": ttlh_colon, "diag": diag_hard,
        }

    if args.mode in ("all", "lora"):
        print("\n--- [4/4] Measuring Well-Tuned Rank-8 LoRA (AG-News, 640 backprop steps) across all 6 capabilities ---")
        lora_sb, lora_meta = build_lora_agnews_sandbox("openai-community/gpt2", gpt2.tokenizer, ag)
        lora_ag = evaluate_kway(lora_sb, ag["test_x"], ag["test_y"], ag["fmt"], ag["classes"])
        lora_wt = lora_sb.compute_perplexity(wt["val_ppl"])
        lora_hs = evaluate_hellaswag(lora_sb, hellaswag_items)
        lora_fact = evaluate_factual(lora_sb, FACTUAL_COMPLETIONS)
        lora_code_ppl = lora_sb.compute_perplexity(PYTHON_CODE_SNIPPETS)
        lora_colon = evaluate_distribution_drift(base_colon_logits, lora_sb, ADVERSARIAL_COLON_PROMPTS)
        print(f"LoRA (r=8) | AG-News={lora_ag['acc_kway']:5.1f}% (Top1={lora_ag['acc_top1']:5.1f}%) | "
              f"HellaSwag={lora_hs:5.1f}% | Facts={lora_fact['top1_acc']:5.1f}% (lp={lora_fact['mean_logp']:.2f}) | "
              f"Code PPL={lora_code_ppl:5.2f} | WT2 PPL={lora_wt:5.2f} | "
              f"Adv-Colon: KL={lora_colon['mean_kl']:.5f}, Agree={lora_colon['top1_agree_pct']}%")
        payload["results"]["lora_r8"] = {
            "ag_news": lora_ag, "hellaswag_100": lora_hs, "factual_25": lora_fact,
            "python_code_ppl": round(lora_code_ppl, 4), "wikitext2_ppl": round(lora_wt, 4),
            "adversarial_colon": lora_colon, **lora_meta,
        }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved results (mode={args.mode}) in {time.time() - t0:.1f}s to {out_path}")


if __name__ == "__main__":
    main()
