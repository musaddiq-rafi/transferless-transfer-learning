"""
Standard vs. hardened context gate on GPT-2 over all eight calibration draws (n=800 SST-2, n=1000 AG-News).
The hardened gate adds ten unlabeled colon-ended prompts to the neutral negatives.
Saves results/hardened_gate_8draw_results.json.
"""
import json, numpy as np, torch
from benchmark_public import load_public_benchmarks, fit_cv_multiclass_ridge
from check_capabilities import ADVERSARIAL_COLON_PROMPTS as ADV
from test_paraphrase_gate import UNLABELED_COLON_DISTRACTORS as DIS, eval_adversarial_fast
from robustness_check import *
torch.set_grad_enabled(False)
data = load_public_benchmarks(); an, neu, val = (data["wikitext"][k] for k in ("anchors", "neutral_calib", "val_ppl"))
splits = build_splits(data)
d = TTLSandbox(DONOR); A = collect(d, an, splits, [27]); del d
g = TTLSandbox(RECIPIENTS["gpt2"]); B = collect(g, an, splits, [11]); mlp, norm = g.get_mlp_module(11), final_norm(g)
U = g.model.get_output_embeddings().weight; base = [p.clone() for p in mlp.parameters()]
X = g.collect_mlp_inputs(neu, [11], position="all")[11]; H = np.vstack([X, g.collect_mlp_inputs(DIS, [11], position="last")[11]])
quiet, _ = g.find_quiet_mlp_units(neu, 11, k=9); bp = g.compute_perplexity(val)
st = last_token_states(g, ADV, [11]); ax, ar = torch.tensor(st[11]), torch.tensor(st["resid"]); am = mlp(ax); al = norm(ar) @ U.T
out = {}
for task, sp in splits.items():
    K = sp["K"]; ids = [g.tokenizer.encode(c, add_special_tokens=False)[0] for c in sp["classes"]]
    tx, tr = (torch.tensor(B[task]["test"]["large"][k]) for k in (11, "resid")); mb = mlp(tx); y = np.array(sp["test"]["large"][1]); out[task] = {}
    for gate, N in (("standard", X), ("hardened", H)):
        rows = []
        for s, (x, yy) in enumerate(sp["draws"]):
            HA, HB = A[task]["draws"][s][27], B[task]["draws"][s][11]
            W = unit_cols(fit_cross_arch_translator(np.vstack([B["anchors"][11], HB]), np.vstack([A["anchors"][27], HA]))[0] @ fit_cv_multiclass_ridge(HA, yy, K)[0])
            k, b, v, _ = build_multiclass_diff_kv_circuit(g, W, HB, N, [sp["fmt"](t) for t in x], sp["classes"], target_mode_logit=10.5, target_cls_logit=7.0)
            g.apply_mlp_kv_patch(11, quiet[:2 * K + 1], k, b, v)
            lg = norm(tr - mb + mlp(tx)) @ U.T
            r = {"kway": 100 * float((lg[:, ids].argmax(1).numpy() == y).mean()), "top1": 100 * float((lg.argmax(1).numpy() == np.array(ids)[y]).mean()), "dppl": g.compute_perplexity(val) - bp}
            r.update(eval_adversarial_fast(norm, U, mlp, ax, ar, am, al, quiet[:2 * K + 1])); rows.append(r)
            for p, o in zip(mlp.parameters(), base): p.copy_(o)
            g.stats.edits.clear()
        m = {k: [round(float(np.mean([r[k] for r in rows])), 4), round(float(np.std([r[k] for r in rows], ddof=1)), 4)] for k in rows[0]}
        out[task][gate] = {"mean_sd": m, "per_draw": rows}; print(task, gate, m, flush=True)
json.dump(out, open("results/hardened_gate_8draw_results.json", "w"), indent=2)
