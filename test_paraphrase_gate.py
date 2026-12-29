"""
Experiment 2 (Journal Upgrade): Fixing Prompt-Template Fragility via Multi-Template Gate Calibration.

Tests whether calibrating TTL's context gate C(x) (and optionally translator M) on diverse
unlabeled prompt templates rescues strict 50k-vocab Top-1 accuracy on COMPLETELY UNSEEN
paraphrased templates — while preserving WikiText-2 perplexity and adversarial colon-prompt
specificity.

Strict zero-leakage protocol:
  - 12 distinct prompt templates per task (AG-News and SST-2), split 6 Train / 6 Held-Out Unseen.
  - Held-out templates include both colon-ended paraphrases AND non-colon natural phrasings.
  - Donor A (SmolLM2-135M-Instruct) trains its linear readout W_A on the canonical template ONLY
    (plus a multi-template donor variant for comparison). Recipient B (GPT-2) sees ZERO labels.
  - Evaluates K-way accuracy, strict 50k-vocab Top-1 accuracy, gate activation rate,
    WikiText-2 validation PPL, and 20 adversarial non-target colon-ended prompts.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_public import fit_cv_multiclass_ridge, load_public_benchmarks
from check_capabilities import ADVERSARIAL_COLON_PROMPTS
from robustness_check import DONOR, DONOR_LAYER, final_norm, last_token_states, unit_cols
from sandbox import TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import build_multiclass_diff_kv_circuit


# 6 Training templates (template 0 = canonical published template) + 6 Unseen Held-Out Paraphrases
AGNEWS_TRAIN_TEMPLATES: List[Tuple[str, Callable[[str], str]]] = [
    ("canonical",    lambda t: f"Article: {t}\nCategory:"),
    ("headline_top", lambda t: f"Headline: {t}\nTopic:"),
    ("news_sec",     lambda t: f"News: {t}\nSection:"),
    ("story_cls",    lambda t: f"Story: {t}\nClass:"),
    ("nocolon_cat",  lambda t: f"News report: {t}\nThe category is"),
    ("nocolon_sec",  lambda t: f"Headline: {t}\nThe section is"),
]

AGNEWS_UNSEEN_TEMPLATES: List[Tuple[str, Callable[[str], str]]] = [
    ("unseen_item_cat",   lambda t: f"News item: {t}\nCategory:"),
    ("unseen_text_top",   lambda t: f"Text: {t}\nTopic:"),
    ("unseen_brief_dom",  lambda t: f"Brief: {t}\nDomain:"),
    ("unseen_press_desk", lambda t: f"Press release: {t}\nDesk:"),
    ("unseen_nocolon_is", lambda t: f"Article: {t}\nThis article belongs to"),
    ("unseen_nocolon_q",  lambda t: f"Read this headline: {t}\nThe main topic is"),
]

SST2_TRAIN_TEMPLATES: List[Tuple[str, Callable[[str], str]]] = [
    ("canonical",     lambda t: f"Review: {t}\nSentiment:"),
    ("movie_tone",    lambda t: f"Movie review: {t}\nTone:"),
    ("comment_pol",   lambda t: f"Comment: {t}\nPolarity:"),
    ("critique_ver",  lambda t: f"Critique: {t}\nVerdict:"),
    ("nocolon_feel",  lambda t: f"Movie comment: {t}\nThe tone is"),
    ("nocolon_ver",   lambda t: f"Quote: {t}\nThis review sounds"),
]

SST2_UNSEEN_TEMPLATES: List[Tuple[str, Callable[[str], str]]] = [
    ("unseen_film_sent",  lambda t: f"Film review: {t}\nSentiment:"),
    ("unseen_text_op",    lambda t: f"Text: {t}\nOpinion:"),
    ("unseen_line_mood",  lambda t: f"Line: {t}\nMood:"),
    ("unseen_blurb_rat",  lambda t: f"Blurb: {t}\nRating:"),
    ("unseen_nocolon_is", lambda t: f"Review: {t}\nThe sentiment is"),
    ("unseen_nocolon_ov", lambda t: f"Read this movie review: {t}\nOverall this review is"),
]

# Separate unlabeled generic colon distractors (DISJOINT from ADVERSARIAL_COLON_PROMPTS!)
UNLABELED_COLON_DISTRACTORS: List[str] = [
    "City: Paris\nCountry:",
    "Fruit: Apple\nColor:",
    "Language: French\nRegion:",
    "Equation: 7 * 8\nValue:",
    "Term: Gravity\nDefinition:",
    "Task: Fix the typo in line four.\nStatus:",
    "Log: Server restarted at midnight.\nSeverity:",
    "def multiply(x, y):",
    "while count < limit:",
    "class StudentRecord:",
]


def eval_states_kway_top1(
    norm,
    U_full: torch.Tensor,
    U_cls: torch.Tensor,
    cls_ids: List[int],
    mlp,
    mlp_base: torch.Tensor,
    x_t: torch.Tensor,
    r_t: torch.Tensor,
    y: np.ndarray,
    units: np.ndarray,
) -> dict:
    with torch.no_grad():
        # Check gate activation on mode neuron (units[0])
        # Compute patched residual
        resid_new = r_t - mlp_base + mlp(x_t)
        h_n = norm(resid_new)
        cls_lg = (h_n @ U_cls.T).numpy()
        kway = 100.0 * float((cls_lg.argmax(1) == y).mean())
        top1_hits = 0
        for s in range(0, len(h_n), 100):
            preds = (h_n[s:s + 100] @ U_full.T).argmax(1).numpy()
            for j, pid in enumerate(preds):
                if int(pid) == cls_ids[int(y[s + j])]:
                    top1_hits += 1
        top1 = 100.0 * top1_hits / len(y)
        # Measure mode-neuron activation rate (units[0] > 0.5)
        pre = (x_t @ mlp.c_fc.weight[:, units[0]] + mlp.c_fc.bias[units[0]]).numpy()
        gate_open = 100.0 * float((pre > 0.5).mean())
    return {
        "kway": round(kway, 1),
        "top1": round(top1, 1),
        "gate_open_pct": round(gate_open, 1),
    }


def eval_adversarial_fast(
    norm,
    U_full: torch.Tensor,
    mlp,
    adv_x_t: torch.Tensor,
    adv_r_t: torch.Tensor,
    adv_mlp_base: torch.Tensor,
    base_adv_logits: torch.Tensor,
    units: np.ndarray,
) -> dict:
    with torch.no_grad():
        resid_new = adv_r_t - adv_mlp_base + mlp(adv_x_t)
        e_lg = norm(resid_new) @ U_full.T
        p_b = F.softmax(base_adv_logits, dim=-1)
        log_p_b = F.log_softmax(base_adv_logits, dim=-1)
        log_p_e = F.log_softmax(e_lg, dim=-1)
        kls = torch.clamp(torch.sum(p_b * (log_p_b - log_p_e), dim=-1), min=0.0)
        agree = (e_lg.argmax(-1) == base_adv_logits.argmax(-1)).float()
        # False trigger: any edited unit pre-activation > 0.0
        pre = adv_x_t @ mlp.c_fc.weight[:, units] + mlp.c_fc.bias[units]
        false_trig = (pre.max(dim=-1).values > 0.0).float()
    return {
        "adv_kl": round(float(kls.mean().item()), 4),
        "adv_agree": round(100.0 * float(agree.mean().item()), 1),
        "adv_false_trig_pct": round(100.0 * float(false_trig.mean().item()), 1),
        "adv_false_trig_count": int(false_trig.sum().item()),
    }


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    data = load_public_benchmarks()
    anchors = data["wikitext"]["anchors"]
    neutral = data["wikitext"]["neutral_calib"]
    wt_val = data["wikitext"]["val_ppl"]

    donor = TTLSandbox(DONOR)
    gpt2 = TTLSandbox("openai-community/gpt2")
    layer_b = gpt2.num_layers - 1
    mlp = gpt2.get_mlp_module(layer_b)
    norm = final_norm(gpt2)
    U_full = gpt2.model.get_output_embeddings().weight

    X_neu_plain = gpt2.collect_mlp_inputs(neutral, [layer_b], position="all")[layer_b]
    X_dist = gpt2.collect_mlp_inputs(UNLABELED_COLON_DISTRACTORS, [layer_b], position="last")[layer_b]
    X_neu_hard = np.vstack([X_neu_plain, X_dist])
    quiet, _ = gpt2.find_quiet_mlp_units(neutral, layer_b, k=9)
    base_params = [p.clone() for p in mlp.parameters()]
    base_ppl = gpt2.compute_perplexity(wt_val)

    def restore():
        for p, b in zip(mlp.parameters(), base_params):
            p.copy_(b)
        gpt2.stats.edits.clear()

    # Cache adversarial colon prompts
    adv_st = last_token_states(gpt2, ADVERSARIAL_COLON_PROMPTS, [layer_b])
    adv_x_t = torch.tensor(adv_st[layer_b])
    adv_r_t = torch.tensor(adv_st["resid"])
    adv_mlp_base = mlp(adv_x_t)
    base_adv_logits = norm(adv_r_t) @ U_full.T

    # Cache WikiText-2 anchor states on Donor and Recipient
    wt_A = last_token_states(donor, anchors, [DONOR_LAYER])[DONOR_LAYER]
    wt_B = last_token_states(gpt2, anchors, [layer_b])[layer_b]

    task_specs = [
        ("ag_news", AGNEWS_TRAIN_TEMPLATES, AGNEWS_UNSEEN_TEMPLATES),
        ("sst2",    SST2_TRAIN_TEMPLATES,   SST2_UNSEEN_TEMPLATES),
    ]

    out = {"experiment": "Multi-template paraphrase-robust gate calibration", "base_wikitext2_ppl": round(base_ppl, 2), "tasks": {}}

    for task, train_tmpls, unseen_tmpls in task_specs:
        td = data[task]
        K = len(td["classes"])
        cls_ids = [gpt2.tokenizer.encode(c, add_special_tokens=False)[0] for c in td["classes"]]
        U_cls = U_full[cls_ids]
        units = quiet[:2 * K + 1]

        calib_x, calib_y = td["calib_x"], np.array(td["calib_y"])
        test_x, test_y = td["test_x"], np.array(td["test_y"])

        print(f"\n=== Task: {task} (K={K}, calib={len(calib_x)}, test={len(test_x)} x 6 unseen = {len(test_x)*6} evals) ===", flush=True)

        # Collect Donor & Recipient states across all 6 train templates for calib_x
        donor_train_st, gpt2_train_st, train_prompt_lists = {}, {}, {}
        for tname, tfmt in train_tmpls:
            pr = [tfmt(t) for t in calib_x]
            train_prompt_lists[tname] = pr
            donor_train_st[tname] = last_token_states(donor, pr, [DONOR_LAYER])[DONOR_LAYER]
            gpt2_train_st[tname] = last_token_states(gpt2, pr, [layer_b])[layer_b]

        # Collect GPT-2 test states on canonical + all 6 unseen templates
        test_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for tname, tfmt in [("canonical", train_tmpls[0][1]), *unseen_tmpls]:
            pr = [tfmt(t) for t in test_x]
            st = last_token_states(gpt2, pr, [layer_b])
            xt, rt = torch.tensor(st[layer_b]), torch.tensor(st["resid"])
            test_sets[tname] = (xt, rt, mlp(xt))

        # Donor readout W_A (canonical template ONLY, and multi-template donor variant)
        W_A_canon, _, _ = fit_cv_multiclass_ridge(donor_train_st["canonical"], calib_y, K)
        H_A_multi = np.vstack([donor_train_st[n] for n, _ in train_tmpls])
        y_multi = np.concatenate([calib_y for _ in train_tmpls])
        W_A_multi, _, _ = fit_cv_multiclass_ridge(H_A_multi, y_multi, K)

        H_B_canon = gpt2_train_st["canonical"]
        H_B_multi = np.vstack([gpt2_train_st[n] for n, _ in train_tmpls])
        prompts_canon = train_prompt_lists["canonical"]
        prompts_multi = [p for n, _ in train_tmpls for p in train_prompt_lists[n]]

        # Translators
        M_canon = fit_cross_arch_translator(np.vstack([wt_B, H_B_canon]), np.vstack([wt_A, donor_train_st["canonical"]]))[0]
        M_multi = fit_cross_arch_translator(np.vstack([wt_B, H_B_multi]), np.vstack([wt_A, H_A_multi]))[0]

        W_B_canon = unit_cols(M_canon @ W_A_canon)
        W_B_multi_align = unit_cols(M_multi @ W_A_canon)    # Donor still 1-template; M & gate multi-template!
        W_B_full_multi = unit_cols(M_multi @ W_A_multi)     # Both donor and alignment multi-template

        # Evaluate 4 TTL gate/alignment regimes + Base GPT-2
        regimes = [
            ("single_template_std",      W_B_canon,       H_B_canon, X_neu_plain, prompts_canon),
            ("single_template_hard",     W_B_canon,       H_B_canon, X_neu_hard,  prompts_canon),
            ("multi_template_gate_only", W_B_canon,       H_B_multi, X_neu_hard,  prompts_multi),
            ("multi_template_align_gate",W_B_multi_align, H_B_multi, X_neu_hard,  prompts_multi),
            ("multi_template_full",      W_B_full_multi,  H_B_multi, X_neu_hard,  prompts_multi),
        ]

        # Base GPT-2 metrics on canonical and unseen templates
        base_res = {}
        for tname, (xt, rt, mb) in test_sets.items():
            h_n = norm(rt)
            cls_lg = (h_n @ U_cls.T).numpy()
            kway = round(100.0 * float((cls_lg.argmax(1) == test_y).mean()), 1)
            base_res[tname] = {"kway": kway, "top1": 0.0}
        unseen_names = [n for n, _ in unseen_tmpls]
        base_unseen_kway = round(float(np.mean([base_res[n]["kway"] for n in unseen_names])), 1)

        task_out = {
            "base_canonical_kway": base_res["canonical"]["kway"],
            "base_unseen_mean_kway": base_unseen_kway,
            "regimes": {},
        }

        for rname, W_B, X_gate_pos, X_gate_neg, pr_for_prior in regimes:
            restore()
            # Use balanced subset of prompts for prior estimation (up to 48)
            step_pr = max(1, len(pr_for_prior) // 48)
            ks, bs, vs, diag = build_multiclass_diff_kv_circuit(
                gpt2, W_B, X_gate_pos, X_gate_neg, pr_for_prior[::step_pr], td["classes"],
                target_mode_logit=10.5, target_cls_logit=7.0,
            )
            gpt2.apply_mlp_kv_patch(layer_b, units, ks, bs, vs)

            per_tmpl = {}
            for tname, (xt, rt, mb) in test_sets.items():
                per_tmpl[tname] = eval_states_kway_top1(norm, U_full, U_cls, cls_ids, mlp, mb, xt, rt, test_y, units)

            adv = eval_adversarial_fast(norm, U_full, mlp, adv_x_t, adv_r_t, adv_mlp_base, base_adv_logits, units)
            ppl = gpt2.compute_perplexity(wt_val)
            restore()

            colon_unseen = [n for n in unseen_names if "nocolon" not in n]
            nocolon_unseen = [n for n in unseen_names if "nocolon" in n]
            row = {
                "canonical": per_tmpl["canonical"],
                "unseen_all_mean": {
                    "kway": round(float(np.mean([per_tmpl[n]["kway"] for n in unseen_names])), 1),
                    "top1": round(float(np.mean([per_tmpl[n]["top1"] for n in unseen_names])), 1),
                    "gate_open_pct": round(float(np.mean([per_tmpl[n]["gate_open_pct"] for n in unseen_names])), 1),
                },
                "unseen_colon_mean": {
                    "kway": round(float(np.mean([per_tmpl[n]["kway"] for n in colon_unseen])), 1),
                    "top1": round(float(np.mean([per_tmpl[n]["top1"] for n in colon_unseen])), 1),
                },
                "unseen_nocolon_mean": {
                    "kway": round(float(np.mean([per_tmpl[n]["kway"] for n in nocolon_unseen])), 1),
                    "top1": round(float(np.mean([per_tmpl[n]["top1"] for n in nocolon_unseen])), 1),
                },
                "per_template": per_tmpl,
                "wt2_ppl": round(ppl, 2),
                "wt2_ppl_delta": round(ppl - base_ppl, 2),
                **adv,
            }
            task_out["regimes"][rname] = row
            print(
                f"  {rname:<26} | Canon K={row['canonical']['kway']:5.1f} T1={row['canonical']['top1']:5.1f} | "
                f"Unseen(6) K={row['unseen_all_mean']['kway']:5.1f} T1={row['unseen_all_mean']['top1']:5.1f} "
                f"(Colon T1={row['unseen_colon_mean']['top1']:5.1f}, NoCol T1={row['unseen_nocolon_mean']['top1']:5.1f}) | "
                f"dPPL={row['wt2_ppl_delta']:+5.2f} | AdvKL={row['adv_kl']:.4f} Agree={row['adv_agree']:.1f}% FT={row['adv_false_trig_count']}/20",
                flush=True,
            )

        out["tasks"][task] = task_out

    out["wall_time_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "paraphrase_gate_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} ({out['wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
