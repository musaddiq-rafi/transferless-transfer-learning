"""
Experiment 4 (Journal Upgrade):
  Part 1: Three New Multi-Class Benchmarks (5 calibration draws, SmolLM2-135M-Instruct -> GPT-2 & Pythia-160M):
            - TREC-6      (K=6 question types,   13 quiet units, full 500 official test)
            - Emotion-6   (K=6 emotions,         13 quiet units, 600 test)
            - DBPedia-14  (K=14 ontology topics, 29 quiet units, 700 test)
          Includes full controls: Base, Label-Bias Removed, Random Control, TTL, TTL-Disjoint,
          Same-Model Oracle, Donor Probe, and WikiText-2 dPPL.
  Part 2: Mechanistic & Scaling Ablations (SmolLM2-135M-Instruct -> GPT-2):
            - Anchor Sample Efficiency Curve (N_anchors in {10, 20, 40, 80, 120, 200})
            - 4-Skill Simultaneous Stacking Capacity (SST-2 + AG-News + TREC-6 + Emotion-6 = 40 quiet units,
              0.049% of weights, measuring inter-task forgetting, WikiText-2 PPL, and selective removal)
            - Automatic Zero-Recipient-Label Donor Layer Selection (Global R^2 vs Task-Subspace Cos * Donor CV)
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from datasets import load_dataset

from benchmark_public import clean_text, fit_cv_multiclass_ridge, load_public_benchmarks, stratified_sample
from robustness_check import DONOR, DONOR_LAYER, RECIPIENTS, final_norm, last_token_states, unit_cols
from sandbox import TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import build_multiclass_diff_kv_circuit


N_DRAWS = 5


def task_subspace_cos(H_B: np.ndarray, H_A: np.ndarray, W_A: np.ndarray, M: np.ndarray) -> float:
    ZA = H_A @ W_A
    ZA = ZA - ZA.mean(0, keepdims=True)
    ZB = H_B @ (M @ W_A)
    ZB = ZB - ZB.mean(0, keepdims=True)
    return float(np.mean([
        np.dot(ZA[:, c], ZB[:, c]) / (np.linalg.norm(ZA[:, c]) * np.linalg.norm(ZB[:, c]) + 1e-8)
        for c in range(W_A.shape[1])
    ]))


def load_extended_benchmarks() -> dict:
    # 1. TREC-6 (coarse labels: 0=DESC, 1=ENTY, 2=ABBR, 3=HUM, 4=NUM, 5=LOC)
    trec = load_dataset("SetFit/TREC-QC")
    trec_tr = [(clean_text(t, 160), int(l)) for t, l in zip(trec["train"]["text"], trec["train"]["label_coarse"]) if len(t) >= 10]
    trec_te = [(clean_text(t, 160), int(l)) for t, l in zip(trec["test"]["text"], trec["test"]["label_coarse"]) if len(t) >= 10]
    # Note: ABBR has 86 train examples in TREC -> 12 per class x 5 draws = 60 <= 86!
    trec_classes = [" description", " entity", " short", " human", " number", " location"]
    trec_fmt = lambda t: f"Question: {t}\nType:"

    # 2. Emotion-6 (0=sadness, 1=joy, 2=love, 3=anger, 4=fear, 5=surprise)
    emo = load_dataset("dair-ai/emotion")
    emo_tr = [(clean_text(t, 160), int(l)) for t, l in zip(emo["train"]["text"], emo["train"]["label"]) if len(t) >= 15]
    emo_te = [(clean_text(t, 160), int(l)) for t, l in zip(emo["test"]["text"], emo["test"]["label"]) if len(t) >= 15]
    # Note: surprise has ~66 test examples -> take full test or 50 per class? Wait: surprise has 66 in test, let's check min class count dynamically!
    emo_classes = [" sadness", " joy", " love", " anger", " fear", " surprise"]
    emo_fmt = lambda t: f"Statement: {t}\nEmotion:"

    # 3. DBPedia-14 (14 ontology classes, 560k train, 70k test)
    db = load_dataset("fancyzhx/dbpedia_14")
    # Sample pool quickly without scanning all 560k rows
    rng_db = np.random.default_rng(42)
    tr_idx = rng_db.choice(len(db["train"]), size=8000, replace=False)
    te_idx = rng_db.choice(len(db["test"]), size=4000, replace=False)
    db_tr = [(clean_text(f"{db['train'][int(i)]['title']}: {db['train'][int(i)]['content']}", 180), int(db["train"][int(i)]["label"])) for i in tr_idx]
    db_te = [(clean_text(f"{db['test'][int(i)]['title']}: {db['test'][int(i)]['content']}", 180), int(db["test"][int(i)]["label"])) for i in te_idx]
    db_classes = [
        " company", " school", " artist", " athlete", " politics", " transport", " building",
        " nature", " village", " animal", " plant", " album", " film", " book",
    ]
    db_fmt = lambda t: f"Entry: {t}\nOntology:"

    def make_draws(train_pool, K, per_class):
        px, py = stratified_sample(train_pool, K, per_class * N_DRAWS, seed=42)
        draws = []
        for s in range(N_DRAWS):
            idx = np.concatenate([np.arange(c * per_class * N_DRAWS + s * per_class, c * per_class * N_DRAWS + (s + 1) * per_class) for c in range(K)])
            draws.append(([px[i] for i in idx], py[idx]))
        return draws

    # For TREC test: use ALL 500 official test examples!
    trec_tx = [t for t, _ in trec_te]
    trec_ty = np.array([l for _, l in trec_te], dtype=np.int64)

    # For Emotion test: check min class count in test split (stratified balanced up to 60/class = 360, or full 2000!)
    emo_counts = {c: sum(1 for _, l in emo_te if l == c) for c in range(6)}
    emo_pc = min(60, min(emo_counts.values()))
    emo_tx, emo_ty = stratified_sample(emo_te, 6, emo_pc, seed=123)

    # For DBPedia-14 test: 50 per class = 700 test examples!
    db_tx, db_ty = stratified_sample(db_te, 14, 50, seed=123)

    return {
        "trec6": {
            "K": 6, "classes": trec_classes, "fmt": trec_fmt,
            "draws": make_draws(trec_tr, 6, 12),   # 72 calib/draw (fits ABBR=86)
            "test_x": trec_tx, "test_y": trec_ty,  # 500 official test
        },
        "emotion6": {
            "K": 6, "classes": emo_classes, "fmt": emo_fmt,
            "draws": make_draws(emo_tr, 6, 20),    # 120 calib/draw
            "test_x": emo_tx, "test_y": emo_ty,    # 360 balanced test
        },
        "dbpedia14": {
            "K": 14, "classes": db_classes, "fmt": db_fmt,
            "draws": make_draws(db_tr, 14, 15),    # 210 calib/draw (15/class)
            "test_x": db_tx, "test_y": db_ty,      # 700 balanced test
        },
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipient", choices=["all", "gpt2", "pythia"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_grad_enabled(False)

    pub_data = load_public_benchmarks()
    ext_tasks = load_extended_benchmarks()
    wt_val = pub_data["wikitext"]["val_ppl"]
    neutral = pub_data["wikitext"]["neutral_calib"]

    # Also pull 200 WikiText-2 train anchors for the anchor-efficiency scaling curve!
    wt_raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    wt_paras = [clean_text(r["text"], 220) for r in wt_raw["train"] if r["text"].strip() and not r["text"].strip().startswith("=") and len(r["text"].strip()) >= 90]
    rng_w = np.random.default_rng(99)
    anchors_200 = [wt_paras[int(i)] for i in rng_w.choice(len(wt_paras), size=200, replace=False)]
    anchors_120 = pub_data["wikitext"]["anchors"]

    cand_layers = [20, 24, 27, 28]
    import pickle
    d_cache = "/tmp/ttl_ext_donor_cache.pkl"
    if os.path.exists(d_cache):
        with open(d_cache, "rb") as f:
            A_anchors_120, A_anchors_200, A_ext, A_pub = pickle.load(f)
        print(f"[Donor] Loaded cached SmolLM2 states from {d_cache}", flush=True)
    else:
        print("[Donor] Caching SmolLM2-135M-Instruct states for TREC-6, Emotion-6, DBPedia-14, SST-2, AG-News, and 200 anchors...", flush=True)
        donor = TTLSandbox(DONOR)
        A_anchors_120 = last_token_states(donor, anchors_120, cand_layers)
        A_anchors_200 = last_token_states(donor, anchors_200, [DONOR_LAYER])[DONOR_LAYER]
        A_ext = {}
        for tname, sp in ext_tasks.items():
            A_ext[tname] = {
                "draws": [last_token_states(donor, [sp["fmt"](t) for t in x], cand_layers) for x, _ in sp["draws"]],
                "test": last_token_states(donor, [sp["fmt"](t) for t in sp["test_x"]], [DONOR_LAYER])[DONOR_LAYER],
            }
        A_pub = {}
        for tname in ("sst2", "ag_news"):
            td = pub_data[tname]
            A_pub[tname] = {
                "calib": last_token_states(donor, [td["fmt"](t) for t in td["calib_x"]], cand_layers),
                "test": last_token_states(donor, [td["fmt"](t) for t in td["test_x"]], [DONOR_LAYER])[DONOR_LAYER],
            }
        del donor
        with open(d_cache, "wb") as f:
            pickle.dump((A_anchors_120, A_anchors_200, A_ext, A_pub), f)
        print(f"  Donor states cached & saved ({time.time() - t0:.0f}s)", flush=True)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "extended_benchmarks_and_scaling_results.json")
    payload = {
        "experiment": "Extended Multi-Class Benchmarks (TREC-6, Emotion-6, DBPedia-14) & Scaling Ablations",
        "donor": DONOR, "n_draws": N_DRAWS, "donor_layer": DONOR_LAYER,
        "extended_benchmarks": {},
        "anchor_efficiency_agnews_gpt2": {},
        "four_skill_stacking_gpt2": {},
        "layer_selection_ablation": {},
    }
    if os.path.exists(out_path):
        with open(out_path) as f:
            payload = json.load(f)

    rec_list = ("gpt2", "pythia") if args.recipient == "all" else (args.recipient,)
    for key in rec_list:
        sb = TTLSandbox(RECIPIENTS[key])
        layer = sb.num_layers - 1
        mlp, norm = sb.get_mlp_module(layer), final_norm(sb)
        U_full = sb.model.get_output_embeddings().weight
        X_neu = sb.collect_mlp_inputs(neutral, [layer], position="all")[layer]
        quiet_60, _ = sb.find_quiet_mlp_units(neutral, layer, k=60)
        base_params = [p.clone() for p in mlp.parameters()]
        base_ppl = sb.compute_perplexity(wt_val)

        def restore():
            for p, b in zip(mlp.parameters(), base_params):
                p.copy_(b)
            sb.stats.edits.clear()

        B_anchors_120 = last_token_states(sb, anchors_120, [layer])[layer]
        B_ext = {}
        for tname, sp in ext_tasks.items():
            B_ext[tname] = {
                "draws": [last_token_states(sb, [sp["fmt"](t) for t in x], [layer]) for x, _ in sp["draws"]],
                "test": last_token_states(sb, [sp["fmt"](t) for t in sp["test_x"]], [layer]),
            }

        rec_res = {}
        layer_sel_res = {}
        for tname, sp in ext_tasks.items():
            K = sp["K"]
            ids = [sb.tokenizer.encode(c, add_special_tokens=False)[0] for c in sp["classes"]]
            U_cls = U_full[ids]
            tx_t = torch.tensor(B_ext[tname]["test"][layer])
            tr_t = torch.tensor(B_ext[tname]["test"]["resid"])
            ty = sp["test_y"]
            mlp_base = mlp(tx_t)
            n_units = 2 * K + 1

            def eval_r(rt: torch.Tensor) -> Tuple[float, float]:
                h_n = norm(rt)
                kw = 100.0 * float(((h_n @ U_cls.T).numpy().argmax(1) == ty).mean())
                t1_hits = 0
                for s in range(0, len(h_n), 100):
                    preds = (h_n[s:s + 100] @ U_full.T).argmax(1).numpy()
                    for j, pid in enumerate(preds):
                        if int(pid) == ids[int(ty[s + j])]:
                            t1_hits += 1
                return round(kw, 1), round(100.0 * t1_hits / len(ty), 1)

            def run_w(W, H_B_t, prs, do_ppl=False):
                restore()
                ks, bs, vs, _ = build_multiclass_diff_kv_circuit(
                    sb, unit_cols(W), H_B_t, X_neu, prs[:40], sp["classes"],
                    target_mode_logit=10.5, target_cls_logit=7.0,
                )
                sb.apply_mlp_kv_patch(layer, quiet_60[:n_units], ks, bs, vs)
                kw, t1 = eval_r(tr_t - mlp_base + mlp(tx_t))
                dp = round(sb.compute_perplexity(wt_val) - base_ppl, 2) if do_ppl else None
                restore()
                return kw, t1, dp

            # Layer selection check on draw 0
            y0 = sp["draws"][0][1]
            H_B0 = B_ext[tname]["draws"][0][layer]
            pr0 = [sp["fmt"](t) for t in sp["draws"][0][0]]
            lsel = {}
            for l in cand_layers:
                H_A0 = A_ext[tname]["draws"][0][l]
                M_l, _, _, r2_l = fit_cross_arch_translator(np.vstack([B_anchors_120, H_B0]), np.vstack([A_anchors_120[l], H_A0]))
                W_A0, _, cv_l = fit_cv_multiclass_ridge(H_A0, y0, K)
                sc = task_subspace_cos(H_B0, H_A0, W_A0, M_l)
                kw_l, t1_l, _ = run_w(M_l @ W_A0, H_B0, pr0)
                lsel[str(l)] = {
                    "global_r2": round(r2_l, 4), "donor_cv": cv_l,
                    "task_sub_cos": round(sc, 4), "joint_score": round(sc * cv_l / 100.0, 4),
                    "ttl_kway": kw_l, "ttl_top1": t1_l,
                }
            layer_sel_res[tname] = lsel

            base_kw, _ = eval_r(tr_t)
            runs: Dict[str, List[Tuple[float, float]]] = {}
            draw0_dppl = None
            for s, (x, y) in enumerate(sp["draws"]):
                H_A, H_B = A_ext[tname]["draws"][s][DONOR_LAYER], B_ext[tname]["draws"][s][layer]
                R_B = B_ext[tname]["draws"][s]["resid"]
                prs = [sp["fmt"](t) for t in x]
                o = (s + 1) % N_DRAWS
                H_Ao, H_Bo = A_ext[tname]["draws"][o][DONOR_LAYER], B_ext[tname]["draws"][o][layer]
                prso = [sp["fmt"](t) for t in sp["draws"][o][0]]

                W_A, _, _ = fit_cv_multiclass_ridge(H_A, y, K)
                M_pub = fit_cross_arch_translator(np.vstack([B_anchors_120, H_B]), np.vstack([A_anchors_120[DONOR_LAYER], H_A]))[0]
                M_dis = fit_cross_arch_translator(np.vstack([B_anchors_120, H_Bo]), np.vstack([A_anchors_120[DONOR_LAYER], H_Ao]))[0]
                W_rnd = np.random.default_rng(5000 + s).standard_normal((H_B.shape[1], K)).astype(np.float32)
                W_orc, _, _ = fit_cv_multiclass_ridge(H_B, y, K)

                prior = (norm(torch.tensor(R_B)) @ U_cls.T).numpy().mean(0)
                pr_kw = round(100.0 * float((((norm(tr_t) @ U_cls.T).numpy() - prior).argmax(1) == ty).mean()), 1)
                dn_kw = round(100.0 * float((((A_ext[tname]["test"] - H_A.mean(0)) @ W_A).argmax(1) == ty).mean()), 1)

                tkw, tt1, dp = run_w(M_pub @ W_A, H_B, prs, do_ppl=(s == 0))
                if s == 0:
                    draw0_dppl = dp
                dkw, dt1, _ = run_w(M_dis @ W_A, H_Bo, prso)
                rkw, rt1, _ = run_w(W_rnd, H_B, prs)
                okw, ot1, _ = run_w(W_orc, H_B, prs)

                for name, val in [
                    ("base", (base_kw, 0.0)), ("base_prior_corrected", (pr_kw, 0.0)),
                    ("random_control", (rkw, rt1)), ("ttl", (tkw, tt1)),
                    ("ttl_disjoint", (dkw, dt1)), ("same_model_oracle", (okw, ot1)),
                    ("donor_probe", (dn_kw, dn_kw)),
                ]:
                    runs.setdefault(name, []).append(val)

            summ = {
                name: {
                    "kway_mean": round(float(np.mean([v[0] for v in vs])), 1),
                    "kway_sd": round(float(np.std([v[0] for v in vs], ddof=1)), 1),
                    "top1_mean": round(float(np.mean([v[1] for v in vs])), 1),
                }
                for name, vs in runs.items()
            }
            pct_w = round(100.0 * (n_units * (2 * sb.hidden_size + 1)) / sb.stats.total_params, 4)
            rec_res[tname] = {
                "K": K, "n_units": n_units, "pct_weights": pct_w, "n_test": int(len(ty)),
                "base_ppl": round(base_ppl, 2), "draw0_ppl_delta": draw0_dppl, "summary": summ,
            }
            print(
                f"[{key:<6} {tname:<9} K={K:2d} units={n_units:2d} ({pct_w:.4f}%)] "
                f"Base={summ['base']['kway_mean']:4.1f} | PriorRem={summ['base_prior_corrected']['kway_mean']:4.1f} | "
                f"Rand={summ['random_control']['kway_mean']:4.1f} | "
                f"TTL={summ['ttl']['kway_mean']:5.1f}+-{summ['ttl']['kway_sd']:3.1f} (T1={summ['ttl']['top1_mean']:4.1f}) | "
                f"Disj={summ['ttl_disjoint']['kway_mean']:5.1f} | Oracle={summ['same_model_oracle']['kway_mean']:5.1f} | "
                f"Donor={summ['donor_probe']['kway_mean']:5.1f} | dPPL={draw0_dppl:+.2f}",
                flush=True,
            )

        payload["extended_benchmarks"][key] = rec_res
        payload["layer_selection_ablation"][key] = layer_sel_res

        # Part 2 Ablations on GPT-2: Anchor Efficiency Curve + 4-Skill Simultaneous Stacking!
        if key == "gpt2":
            print("\n=== Ablation A: Anchor Sample Efficiency Curve (AG-News, SmolLM2 -> GPT-2) ===", flush=True)
            B_anchors_200 = last_token_states(sb, anchors_200, [layer])[layer]
            td_ag = pub_data["ag_news"]
            H_A_ag = A_pub["ag_news"]["calib"][DONOR_LAYER]
            B_ag_cal = last_token_states(sb, [td_ag["fmt"](t) for t in td_ag["calib_x"]], [layer])[layer]
            B_ag_tst = last_token_states(sb, [td_ag["fmt"](t) for t in td_ag["test_x"]], [layer])
            W_A_ag, _, _ = fit_cv_multiclass_ridge(H_A_ag, np.array(td_ag["calib_y"]), 4)
            ids_ag = [sb.tokenizer.encode(c, add_special_tokens=False)[0] for c in td_ag["classes"]]
            U_ag = U_full[ids_ag]
            tx_ag, tr_ag = torch.tensor(B_ag_tst[layer]), torch.tensor(B_ag_tst["resid"])
            mb_ag = mlp(tx_ag)
            y_ag = np.array(td_ag["test_y"])

            anchor_curve = {}
            for n_anc in (0, 10, 20, 40, 80, 120, 200):
                # Test BOTH prose-only (no task prompts in M) and prose+unlabeled task prompts!
                res_n = {}
                for mode in ("prose_plus_task", "prose_only"):
                    if mode == "prose_only" and n_anc == 0:
                        continue
                    if mode == "prose_only":
                        HB_m, HA_m = B_anchors_200[:n_anc], A_anchors_200[:n_anc]
                    else:
                        HB_m = np.vstack([B_anchors_200[:n_anc], B_ag_cal]) if n_anc > 0 else B_ag_cal
                        HA_m = np.vstack([A_anchors_200[:n_anc], H_A_ag]) if n_anc > 0 else H_A_ag
                    M_n, _, _, r2_n = fit_cross_arch_translator(HB_m, HA_m)
                    restore()
                    ks, bs, vs, _ = build_multiclass_diff_kv_circuit(
                        sb, unit_cols(M_n @ W_A_ag), B_ag_cal, X_neu, [td_ag["fmt"](t) for t in td_ag["calib_x"]], td_ag["classes"],
                    )
                    sb.apply_mlp_kv_patch(layer, quiet_60[:9], ks, bs, vs)
                    h_n = norm(tr_ag - mb_ag + mlp(tx_ag))
                    kw = round(100.0 * float(((h_n @ U_ag.T).numpy().argmax(1) == y_ag).mean()), 1)
                    restore()
                    res_n[mode] = {"kway": kw, "unsup_r2": round(r2_n, 4)}
                anchor_curve[str(n_anc)] = res_n
                print(f"  N_prose={n_anc:3d} -> {res_n}", flush=True)
            payload["anchor_efficiency_agnews_gpt2"] = anchor_curve

            print("\n=== Ablation B: 4-Skill Simultaneous Stacking (SST-2 + AG-News + TREC-6 + Emotion-6 = 40 units) ===", flush=True)
            # Prepare all 4 skills (draw 0) with disjoint quiet neuron slots!
            td_ss = pub_data["sst2"]
            B_ss_cal = last_token_states(sb, [td_ss["fmt"](t) for t in td_ss["calib_x"]], [layer])[layer]
            B_ss_tst = last_token_states(sb, [td_ss["fmt"](t) for t in td_ss["test_x"]], [layer])

            stack_specs = [
                ("sst2",     2, td_ss["classes"],           td_ss["fmt"],           td_ss["calib_x"],           np.array(td_ss["calib_y"]),           A_pub["sst2"]["calib"][DONOR_LAYER],      B_ss_cal,                     B_ss_tst,                    np.array(td_ss["test_y"])),
                ("ag_news",  4, td_ag["classes"],           td_ag["fmt"],           td_ag["calib_x"],           np.array(td_ag["calib_y"]),           A_pub["ag_news"]["calib"][DONOR_LAYER],   B_ag_cal,                     B_ag_tst,                    y_ag),
                ("trec6",    6, ext_tasks["trec6"]["classes"],    ext_tasks["trec6"]["fmt"],    ext_tasks["trec6"]["draws"][0][0],    ext_tasks["trec6"]["draws"][0][1],    A_ext["trec6"]["draws"][0][DONOR_LAYER],  B_ext["trec6"]["draws"][0][layer],  B_ext["trec6"]["test"],      ext_tasks["trec6"]["test_y"]),
                ("emotion6", 6, ext_tasks["emotion6"]["classes"], ext_tasks["emotion6"]["fmt"], ext_tasks["emotion6"]["draws"][0][0], ext_tasks["emotion6"]["draws"][0][1], A_ext["emotion6"]["draws"][0][DONOR_LAYER], B_ext["emotion6"]["draws"][0][layer], B_ext["emotion6"]["test"], ext_tasks["emotion6"]["test_y"]),
            ]

            # Compile each patch with mutually exclusive gates (including other tasks' unlabeled prompts as negatives!)
            compiled_patches = {}
            offset = 0
            eval_cache = {}
            for name, K, classes, fmt, cx, cy, HA, HB, Btst, ty in stack_specs:
                other_neg = [x for n2, _, _, _, _, _, _, x, _, _ in stack_specs if n2 != name]
                X_neg_all = np.vstack([X_neu, *other_neg])
                W_A, _, _ = fit_cv_multiclass_ridge(HA, cy, K)
                M_s = fit_cross_arch_translator(np.vstack([B_anchors_120, HB]), np.vstack([A_anchors_120[DONOR_LAYER], HA]))[0]
                ks, bs, vs, _ = build_multiclass_diff_kv_circuit(sb, unit_cols(M_s @ W_A), HB, X_neg_all, [fmt(t) for t in cx[:40]], classes)
                n_u = 2 * K + 1
                units = quiet_60[offset:offset + n_u]
                offset += n_u
                compiled_patches[name] = (units, ks, bs, vs)
                ids_s = [sb.tokenizer.encode(c, add_special_tokens=False)[0] for c in classes]
                xt_s, rt_s = torch.tensor(Btst[layer]), torch.tensor(Btst["resid"])
                eval_cache[name] = (U_full[ids_s], xt_s, rt_s, mlp(xt_s), ty)

            def eval_all_four(active_names: List[str]) -> dict:
                restore()
                total_u = 0
                for nm in active_names:
                    u, ks, bs, vs = compiled_patches[nm]
                    sb.apply_mlp_kv_patch(layer, u, ks, bs, vs)
                    total_u += len(u)
                accs = {}
                for nm, (Uc, xt_s, rt_s, mb_s, ty) in eval_cache.items():
                    h_n = norm(rt_s - mb_s + mlp(xt_s))
                    accs[nm] = round(100.0 * float(((h_n @ Uc.T).numpy().argmax(1) == ty).mean()), 1)
                ppl = round(sb.compute_perplexity(wt_val), 2)
                restore()
                return {
                    "active": list(active_names),
                    "total_units": total_u,
                    "pct_weights": round(100.0 * (total_u * (2 * sb.hidden_size + 1)) / sb.stats.total_params, 4),
                    "accs": accs,
                    "wt2_ppl": ppl,
                    "wt2_ppl_delta": round(ppl - base_ppl, 2),
                }

            stages = [
                ("0_base",                []),
                ("1_sst2",                ["sst2"]),
                ("2_plus_agnews",         ["sst2", "ag_news"]),
                ("3_plus_trec6",          ["sst2", "ag_news", "trec6"]),
                ("4_plus_emotion6",       ["sst2", "ag_news", "trec6", "emotion6"]),
                ("5_remove_ag_and_trec",  ["sst2", "emotion6"]),
            ]
            stack_out = {}
            for st_name, act in stages:
                r = eval_all_four(act)
                stack_out[st_name] = r
                print(f"  {st_name:<22} (u={r['total_units']:2d}, {r['pct_weights']:.4f}%) | {r['accs']} | PPL={r['wt2_ppl']:.2f} ({r['wt2_ppl_delta']:+.2f})", flush=True)
            payload["four_skill_stacking_gpt2"] = stack_out

    payload["wall_time_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "extended_benchmarks_and_scaling_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_path} ({payload['wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
