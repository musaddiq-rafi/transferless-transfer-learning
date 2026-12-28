"""
Robustness of the SmolLM2 -> {GPT-2, Pythia} transfers in benchmark_public.py.

Repeats the published pipeline over 8 calibration draws and larger test sets, and adds:
  - ttl_disjoint:         align M and calibrate on unlabeled prompts the donor probe was NOT trained on
  - ttl_prose_only:       align M on WikiText-2 prose only
  - base_prior_corrected: no weight edit; subtract the mean class logits over the unlabeled prompts
and reports what each candidate donor layer would give (draw 0).

TTL edits only the last MLP, so each prompt is run once and patched logits are recomputed from the cached
MLP input and pre-final-norm residual.

  python robustness_check.py --recipient gpt2
  python robustness_check.py --recipient pythia
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset

from benchmark_public import clean_text, fit_cv_multiclass_ridge, load_public_benchmarks, stratified_sample
from sandbox import TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import build_multiclass_diff_kv_circuit

DONOR = "HuggingFaceTB/SmolLM2-135M-Instruct"
RECIPIENTS = {"gpt2": "openai-community/gpt2", "pythia": "EleutherAI/pythia-160m"}
N_DRAWS, DONOR_LAYER, CAND_LAYERS = 8, 27, (20, 24, 27, 28)


def build_splits(data: dict) -> dict:
    sst2, ag = load_dataset("nyu-mll/glue", "sst2"), load_dataset("fancyzhx/ag_news")

    def raw(ds, col, min_len):
        return [(clean_text(t, 180), l) for t, l in zip(ds[col], ds["label"]) if len(t) >= min_len]

    out = {}
    for task, train, test, per_test in [
        ("sst2", raw(sst2["train"], "sentence", 25), raw(sst2["validation"], "sentence", 20), 400),
        ("ag_news", raw(ag["train"], "text", 40), raw(ag["test"], "text", 40), 250),
    ]:
        td = data[task]
        K = len(td["classes"])
        pc = len(td["calib_x"]) // K
        used = set(td["calib_x"])
        px, py = stratified_sample([r for r in train if r[0] not in used], K, pc * 10, seed=7)
        draws = [(td["calib_x"], np.array(td["calib_y"]))]  # draw 0 = the published calibration set
        for s in range(N_DRAWS - 1):
            idx = np.concatenate([np.arange(c * pc * 10 + s * pc, c * pc * 10 + (s + 1) * pc) for c in range(K)])
            draws.append(([px[i] for i in idx], py[idx]))
        big_x, big_y = stratified_sample(test, K, per_test, seed=123)
        out[task] = {"K": K, "classes": td["classes"], "fmt": td["fmt"], "draws": draws,
                     "test": {"paper": (td["test_x"], np.array(td["test_y"])), "large": (big_x, big_y)}}
    return out


def final_norm(sb: TTLSandbox):
    return {"gpt2": lambda m: m.transformer.ln_f, "gpt_neox": lambda m: m.gpt_neox.final_layer_norm,
            "llama": lambda m: m.model.norm}[sb.arch_family](sb.model)


def last_token_states(sb: TTLSandbox, texts, layers, batch: int = 16) -> dict:
    """Last-token MLP inputs per layer, plus the residual entering the final norm ("resid")."""
    cap, out = {}, {k: [None] * len(texts) for k in [*layers, "resid"]}
    hooks = [sb.get_mlp_module(l).register_forward_hook(lambda _m, i, _o, l=l: cap.__setitem__(l, i[0])) for l in layers]
    hooks.append(final_norm(sb).register_forward_hook(lambda _m, i, _o: cap.__setitem__("resid", i[0])))
    sb.tokenizer.padding_side = "right"
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = sb.tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True)
            sb.model.base_model(**enc)
            last = enc["attention_mask"].sum(1) - 1
            for k in out:
                for row, i in enumerate(idx):
                    out[k][i] = cap[k][row, last[row]].numpy().copy()
    finally:
        for h in hooks:
            h.remove()
    return {k: np.stack(v) for k, v in out.items()}


def collect(sb: TTLSandbox, anchors, splits, layers) -> dict:
    out = {"anchors": last_token_states(sb, anchors, layers)}
    for task, sp in splits.items():
        f = sp["fmt"]
        out[task] = {"draws": [last_token_states(sb, [f(t) for t in x], layers) for x, _ in sp["draws"]],
                     "test": {n: last_token_states(sb, [f(t) for t in x], layers) for n, (x, _) in sp["test"].items()}}
    return out


def unit_cols(W: np.ndarray) -> np.ndarray:
    return W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipient", choices=list(RECIPIENTS), required=True)
    key = ap.parse_args().recipient
    t0 = time.time()
    torch.set_grad_enabled(False)

    data = load_public_benchmarks()
    anchors, neutral = data["wikitext"]["anchors"], data["wikitext"]["neutral_calib"]
    splits = build_splits(data)

    donor = TTLSandbox(DONOR)
    A = collect(donor, anchors, splits, CAND_LAYERS)
    del donor
    print(f"donor states cached ({time.time() - t0:.0f}s)", flush=True)

    sb = TTLSandbox(RECIPIENTS[key])
    layer = sb.num_layers - 1
    B = collect(sb, anchors, splits, [layer])
    print(f"recipient states cached ({time.time() - t0:.0f}s)", flush=True)
    mlp, norm = sb.get_mlp_module(layer), final_norm(sb)
    X_neu = sb.collect_mlp_inputs(neutral, [layer], position="all")[layer]
    quiet, _ = sb.find_quiet_mlp_units(neutral, layer, k=9)
    base_params = [p.clone() for p in mlp.parameters()]

    def restore():
        for p, b in zip(mlp.parameters(), base_params):
            p.copy_(b)
        sb.stats.edits.clear()

    results = {}
    for task, sp in splits.items():
        K, td_A, td_B = sp["K"], A[task], B[task]
        ids = [sb.tokenizer.encode(c, add_special_tokens=False)[0] for c in sp["classes"]]
        U = sb.model.get_output_embeddings().weight[ids]

        def class_logits(resid):
            return (norm(torch.as_tensor(resid)) @ U.T).numpy()

        def accuracy(logits_by_test):
            return {n: round(100.0 * float((lg.argmax(1) == sp["test"][n][1]).mean()), 1) for n, lg in logits_by_test.items()}

        cached = {n: (torch.tensor(s[layer]), torch.tensor(s["resid"])) for n, s in td_B["test"].items()}
        mlp_base = {n: mlp(x) for n, (x, _) in cached.items()}

        def patched(W, X_task, prompts):
            restore()
            ks, bs, vs, _ = build_multiclass_diff_kv_circuit(sb, unit_cols(W), X_task, X_neu, prompts, sp["classes"],
                                                             target_mode_logit=10.5, target_cls_logit=7.0)
            sb.apply_mlp_kv_patch(layer, quiet[:2 * K + 1], ks, bs, vs)
            acc = accuracy({n: class_logits(r - mlp_base[n] + mlp(x)) for n, (x, r) in cached.items()})
            restore()
            return acc

        wt_A, wt_B = A["anchors"], B["anchors"][layer]
        runs: dict = {}
        for s, (x, y) in enumerate(sp["draws"]):
            H_A, H_B, prompts = td_A["draws"][s][DONOR_LAYER], td_B["draws"][s][layer], [sp["fmt"](t) for t in x]
            o = (s + 1) % N_DRAWS
            H_Ao, H_Bo, prompts_o = td_A["draws"][o][DONOR_LAYER], td_B["draws"][o][layer], [sp["fmt"](t) for t in sp["draws"][o][0]]
            W_A, _, _ = fit_cv_multiclass_ridge(H_A, y, K)
            mu = H_A.mean(0)
            M_pub = fit_cross_arch_translator(np.vstack([wt_B, H_B]), np.vstack([wt_A[DONOR_LAYER], H_A]))[0]
            M_dis = fit_cross_arch_translator(np.vstack([wt_B, H_Bo]), np.vstack([wt_A[DONOR_LAYER], H_Ao]))[0]
            M_wt = fit_cross_arch_translator(wt_B, wt_A[DONOR_LAYER])[0]
            W_rand = np.random.default_rng(1000 + s).standard_normal((H_B.shape[1], K)).astype(np.float32)
            prior = class_logits(td_B["draws"][s]["resid"]).mean(0)
            row = {
                "base": accuracy({n: class_logits(r) for n, (_, r) in cached.items()}),
                "base_prior_corrected": accuracy({n: class_logits(r) - prior for n, (_, r) in cached.items()}),
                "random_control": patched(W_rand, H_B, prompts),
                "ttl_published": patched(M_pub @ W_A, H_B, prompts),
                "ttl_disjoint": patched(M_dis @ W_A, H_Bo, prompts_o),
                "ttl_prose_only": patched(M_wt @ W_A, H_B, prompts),
                "same_model_oracle": patched(fit_cv_multiclass_ridge(H_B, y, K)[0], H_B, prompts),
                "donor_probe": accuracy({n: (st[DONOR_LAYER] - mu) @ W_A for n, st in td_A["test"].items()}),
            }
            row["donor_probe"]["own_calibration_prompts"] = round(100.0 * float((((H_A - mu) @ W_A).argmax(1) == y).mean()), 1)
            for name, acc in row.items():
                runs.setdefault(name, []).append(acc)

        layer_table = {}
        y0 = sp["draws"][0][1]
        prompts0 = [sp["fmt"](t) for t in sp["draws"][0][0]]
        for l in CAND_LAYERS:
            H_A, H_B = td_A["draws"][0][l], td_B["draws"][0][layer]
            M, _, _, r2 = fit_cross_arch_translator(np.vstack([wt_B, H_B]), np.vstack([wt_A[l], H_A]))
            W_A, _, cv = fit_cv_multiclass_ridge(H_A, y0, K)
            layer_table[str(l)] = {"unsup_r2": round(r2, 4), "donor_cv_acc": cv, "ttl_acc": patched(M @ W_A, H_B, prompts0)}

        summary = {}
        print(f"\n{key} / {task}: draw 0 on the published test set | mean +- sd over {N_DRAWS} draws, n={len(sp['test']['large'][1])}")
        for name, rows in runs.items():
            large = np.array([r["large"] for r in rows])
            summary[name] = {"mean": round(float(large.mean()), 1), "sd": round(float(large.std(ddof=1)), 1)}
            print(f"  {name:<22}{rows[0]['paper']:6.1f} | {summary[name]['mean']:5.1f} +- {summary[name]['sd']:.1f}")
        for l, r in layer_table.items():
            print(f"  donor layer {l}: R2={r['unsup_r2']:.4f} donorCV={r['donor_cv_acc']} TTL={r['ttl_acc']}")
        results[task] = {"n_large": len(sp["test"]["large"][1]), "large_test_summary": summary, "per_draw": runs, "donor_layers_draw0": layer_table}

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"robustness_{key}_results.json")
    with open(out_path, "w") as f:
        json.dump({"experiment": "Robustness of cross-architecture transfer", "donor": DONOR, "recipient": RECIPIENTS[key],
                   "n_draws": N_DRAWS, "donor_layer": DONOR_LAYER, "wall_time_s": round(time.time() - t0, 1), "tasks": results}, f, indent=2)
    print(f"\nSaved {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
