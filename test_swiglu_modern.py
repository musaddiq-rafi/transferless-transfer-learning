"""
Test D — Modern Bias-Free SwiGLU + RMSNorm Bidirectional Cross-Architecture Transfer.

Proves that Transferless Transfer Learning works natively on MODERN bias-free SwiGLU
+ RMSNorm + GQA LLM architectures using ONLY (K + 1) quiet MLP neurons (HALF as many
as GELU models, ZERO bias parameters, ZERO gradients, ZERO labels on the recipient!):

  Direction 1 (Big Modern Qwen -> Small Modern Llama Base):
    Donor A:     Qwen/Qwen2.5-0.5B          (Qwen2 arch, 494M, 24L, d=896, SwiGLU, vocab=151,936)
    Recipient B: HuggingFaceTB/SmolLM2-135M (Llama arch, 135M, 30L, d=576, SwiGLU, vocab=49,152)
    -> 5 quiet SwiGLU neurons = 8,640 weights (0.00642% of SmolLM2-135M)!

  Direction 2 (Small Modern Llama -> Big 0.5B Modern Qwen Base):
    Donor A:     HuggingFaceTB/SmolLM2-135M-Instruct (Llama arch, 135M, 30L, d=576, SwiGLU)
    Recipient B: Qwen/Qwen2.5-0.5B                   (Qwen2 arch, 494M, 24L, d=896, SwiGLU)
    -> 5 quiet SwiGLU neurons = 13,440 weights (0.00272% of Qwen2.5-0.5B)!

Hardware-native SwiGLU KV Circuit (for K classes, using ONLY K+1 neurons, ZERO biases):
  MLP(x) = W_down ( SiLU(W_gate x) * (W_up x) )
  - Neuron 0 (mode):
      gate = beta_gate * w_gate      (>= +4 on task prompts, <= -10 on neutral English -> SiLU ~ 0!)
      up   = u_const / mean_silu     (u_const^T x ≈ 1.0 on task prompts)
      down = mode_norm * v_mode_bal  (lifts K class tokens to Top-1 & cancels unlabeled prior bias)
  - Neurons 1..K (signed class c — ONLY 1 neuron per class!):
      gate = beta_gate * w_gate      (identical zero-forgetting context gate!)
      up   = (w_skill_c - tau_c * u_const) / (scale_c * mean_silu)
      down = cls_norm * v_cls[c]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_public import (
    evaluate_kway,
    fit_cv_multiclass_ridge,
    load_public_benchmarks,
)
from sandbox import GradientForbiddenError, TTLSandbox
from smoke_test_b import fit_cross_arch_translator


def fit_homogeneous_gate(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    neg_target: float = -2.0,
    reg_frac: float = 0.02,
) -> np.ndarray:
    """
    Solve a BIAS-FREE homogeneous linear gate w_gate in R^d such that:
      X_pos @ w_gate > 0   (task prompts)
      X_neg @ w_gate < 0   (neutral English tokens)
    Pure closed-form weighted un-centered Ridge — ZERO gradients, ZERO bias term!
    """
    N1, d = X_pos.shape
    N0 = X_neg.shape[0]
    A = (X_pos.T @ X_pos) / max(1, N1) + (X_neg.T @ X_neg) / max(1, N0)
    lam = reg_frac * float(np.trace(A)) / d
    rhs = (1.0 * X_pos.mean(axis=0)) + (neg_target * X_neg.mean(axis=0))
    w = np.linalg.solve(A + lam * np.eye(d), rhs)
    w = w / (np.linalg.norm(w) + 1e-8)
    return w.astype(np.float32)


def fit_implicit_constant(X: np.ndarray, reg_frac: float = 0.05) -> np.ndarray:
    """
    Solve closed-form u_const in R^d such that X @ u_const ≈ 1.0 (implicit bias vector
    for bias-free SwiGLU layers, relying on the consistent template/anisotropic cone).
    """
    N, d = X.shape
    A = (X.T @ X) / max(1, N)
    lam = reg_frac * float(np.trace(A)) / d
    u = np.linalg.solve(A + lam * np.eye(d), X.mean(axis=0))
    return u.astype(np.float32)


def build_swiglu_biasfree_kv_circuit(
    recipient: TTLSandbox,
    W_B_transplanted: np.ndarray,     # (d_B, K) translated from Donor A (0 labels on B!)
    X_task_unlabeled_B: np.ndarray,   # (N_u, d_B) unlabeled task prompt MLP inputs
    X_neu_B: np.ndarray,              # (M, d_B) neutral English MLP inputs
    unlabeled_prompts: Sequence[str],
    class_tokens: Sequence[str],
    target_mode_logit: float = 10.0,
    target_cls_logit: float = 7.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compile a K-class bias-free SwiGLU Key-Value Circuit into ONLY (K + 1) quiet neurons
    (5 neurons for 4-class AG-News!) using ZERO gradients and ZERO labels on Recipient B.
    """
    K = len(class_tokens)
    tok = recipient.tokenizer
    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in class_tokens]

    # 1. Bias-free homogeneous context gate w_gate
    w_gate_raw = fit_homogeneous_gate(X_task_unlabeled_B, X_neu_B, neg_target=-2.5, reg_frac=0.02)
    u_all = fit_implicit_constant(np.vstack([X_task_unlabeled_B, X_neu_B]), reg_frac=0.05)

    # Check separation on neutral English vs task prompts; if any neutral token > 0, shift using u_all!
    pos_scores = X_task_unlabeled_B @ w_gate_raw
    neg_scores = X_neu_B @ w_gate_raw
    neg_hi = float(np.percentile(neg_scores, 99.5))
    pos_lo = float(np.percentile(pos_scores, 5.0))

    # Optimal bias-free shift tau_shift along u_all to place 0 cleanly between neg_hi and pos_lo
    tau_shift = neg_hi + 0.35 * (pos_lo - neg_hi)
    w_gate_shifted = w_gate_raw - tau_shift * u_all
    w_gate_shifted /= (np.linalg.norm(w_gate_shifted) + 1e-8)

    # Verify whether shifted or raw gate has cleaner separation (pick better margin ratio purely on unlabeled!)
    def gate_quality(w):
        p = X_task_unlabeled_B @ w
        n = X_neu_B @ w
        if p.mean() <= 0:
            return -1e9
        p_med = float(np.median(p))
        n_max = float(np.percentile(n, 99.5))
        return (p_med - n_max) / (float(np.std(p)) + float(np.std(n)) + 1e-6) if n_max < 0 else -abs(n_max)

    w_gate = w_gate_shifted if gate_quality(w_gate_shifted) >= gate_quality(w_gate_raw) else w_gate_raw

    # Scale beta_gate so task mean ≈ +4.5 and 99.5th-percentile neutral English <= -9.5 (SiLU(-9.5) ≈ -0.0007)
    p_vals = X_task_unlabeled_B @ w_gate
    n_vals = X_neu_B @ w_gate
    beta_gate = 4.5 / max(float(p_vals.mean()), 1e-4)
    for _ in range(25):
        n_p995 = float(np.percentile(n_vals * beta_gate, 99.5))
        if n_p995 <= -9.5 or float(p_vals.mean() * beta_gate) > 35.0:
            break
        beta_gate *= 1.25

    g_vec = (beta_gate * w_gate).astype(np.float32)
    z_task = X_task_unlabeled_B @ g_vec
    z_neu = X_neu_B @ g_vec
    silu_task = F.silu(torch.tensor(z_task)).numpy()
    silu_neu = F.silu(torch.tensor(z_neu)).numpy()
    mean_silu = max(float(np.mean(silu_task)), 0.5)

    # 2. Implicit constant u_task on task prompts (for bias-free centering of W_up!)
    u_task = fit_implicit_constant(X_task_unlabeled_B, reg_frac=0.05)

    # 3. Exact RMSNorm-aware unembedding directions (NO mean subtraction needed for RMSNorm!)
    W_lm = recipient.get_lm_head_weight().cpu().numpy()   # (vocab, d)
    g_norm = recipient.get_final_norm_weight().cpu().numpy()  # (d,)
    W_lm_mean = W_lm.mean(axis=0)

    def make_u_rms(vec: np.ndarray) -> np.ndarray:
        v = g_norm * vec
        return v / (np.linalg.norm(v) + 1e-8)

    v_raw = np.stack([make_u_rms(W_lm[cid] - W_lm_mean) for cid in cls_ids], axis=0)  # (K, d)
    v_mode = v_raw.mean(axis=0)
    v_mode /= (np.linalg.norm(v_mode) + 1e-8)

    v_cls = np.zeros_like(v_raw)
    v_raw_mean = v_raw.mean(axis=0, keepdims=True)
    for c in range(K):
        vc = v_raw[c] - v_raw_mean[0]
        v_cls[c] = vc / (np.linalg.norm(vc) + 1e-8)

    # 4. Purely analytical scale calibration from THIS recipient's measured pre-RMSNorm RMS
    #    and UNLABELED logit gap to Top-1 (ZERO labels, ZERO guessing!)
    rms_h = recipient.measure_final_residual_rms(unlabeled_prompts[:10])
    d_model = recipient.hidden_size
    mode_gain = float(np.mean([(v_mode * g_norm) @ (W_lm[cid] - W_lm_mean) for cid in cls_ids]))
    cls_gain = float(np.mean([(v_cls[c] * g_norm) @ (W_lm[cls_ids[c]] - W_lm_mean) for c in range(K)]))

    # Measure UNLABELED prior logits & gap between current Top-1 token and class tokens
    prior_logits = np.zeros(K, dtype=np.float64)
    top1_logits = []
    n_prior = min(16, len(unlabeled_prompts))
    for p in unlabeled_prompts[:n_prior]:
        lg = recipient.next_token_logits(p)
        top1_logits.append(float(lg.max().item()))
        for c, cid in enumerate(cls_ids):
            prior_logits[c] += float(lg[cid].item())
    prior_logits /= n_prior
    prior_centered = prior_logits - prior_logits.mean()
    gap_to_top1 = max(0.0, float(np.mean(top1_logits)) - float(prior_logits.mean()))

    # Exact closed-form RMSNorm inversion: R = (a * rms_h) / sqrt(max(0.25, 1 - a^2 / d))
    def solve_rmsnorm_radius(target_delta: float, gain: float, r_max: float) -> float:
        a = target_delta / max(gain, 0.2)
        denom = float(np.sqrt(max(0.25, 1.0 - (a * a) / max(1, d_model))))
        return float(np.clip(a * rms_h / denom, 2.0, r_max))

    auto_mode_delta = max(target_mode_logit, gap_to_top1 + 6.5)
    mode_norm = solve_rmsnorm_radius(auto_mode_delta, mode_gain, r_max=450.0)
    cls_norm = solve_rmsnorm_radius(target_cls_logit, cls_gain, r_max=220.0)

    v_mode_bal = mode_norm * v_mode
    for c in range(K):
        shift_c = float(np.clip(prior_centered[c] * rms_h / max(cls_gain, 0.3), -0.5 * mode_norm, 0.5 * mode_norm))
        v_mode_bal = v_mode_bal - shift_c * v_cls[c]

    # 5. Assemble (K + 1) SwiGLU neurons (gate, up, down)
    gates = [g_vec]
    ups = [(u_task / mean_silu).astype(np.float32)]
    downs = [v_mode_bal.astype(np.float32)]

    for c in range(K):
        wc = W_B_transplanted[:, c].astype(np.float32)
        proj = X_task_unlabeled_B @ wc
        tau_c = float(np.mean(proj))
        scale_c = max(float(np.std(proj)), 1e-4)
        # Centered bias-free skill readout: (wc - tau_c * u_task)^T x ≈ (wc^T x - tau_c)
        up_c = (wc - tau_c * u_task) / (scale_c * mean_silu)
        gates.append(g_vec)
        ups.append(up_c.astype(np.float32))
        downs.append((cls_norm * v_cls[c]).astype(np.float32))

    diag = {
        "rms_h": round(rms_h, 3),
        "unlabeled_gap_to_top1": round(gap_to_top1, 2),
        "task_gate_mean": round(float(z_task.mean()), 2),
        "task_gate_min": round(float(z_task.min()), 2),
        "neu_gate_p995": round(float(np.percentile(z_neu, 99.5)), 2),
        "neu_silu_max_abs": round(float(np.max(np.abs(silu_neu))), 5),
        "u_task_std": round(float(np.std(X_task_unlabeled_B @ u_task)), 4),
        "mode_norm": round(mode_norm, 2),
        "cls_norm": round(cls_norm, 2),
    }
    return (
        np.stack(gates, axis=0),
        np.stack(ups, axis=0),
        np.stack(downs, axis=0),
        diag,
    )


def run_direction(
    dir_key: str,
    donor_name: str,
    donor_candidate_layers: Sequence[int],
    recipient_name: str,
    data: dict,
    test_n: int = 200,
    ppl_n: int = 30,
) -> dict:
    t0 = time.time()
    ag = data["ag_news"]
    wt = data["wikitext"]
    K = len(ag["classes"])
    n_neurons = K + 1  # ONLY 5 SwiGLU neurons for 4 classes!
    calib_prompts = [ag["fmt"](t) for t in ag["calib_x"]]

    # Stratified slice if test_n < 200 (ag["test_x"] is ordered 50 per class)
    per_c = test_n // K
    test_x, test_y = [], []
    for c in range(K):
        s = c * 50
        test_x.extend(ag["test_x"][s : s + per_c])
        test_y.extend(ag["test_y"][s : s + per_c])
    test_y = np.array(test_y, dtype=np.int64)
    val_ppl_texts = wt["val_ppl"][:ppl_n]

    print("\n" + "=" * 108)
    print(f"TEST D ({dir_key}): MODERN BIAS-FREE SwiGLU TRANSFER ON OFFICIAL AG-NEWS (N={len(test_x)}) + WIKITEXT-2 ({len(val_ppl_texts)} Val)")
    print(f"  Donor A:     {donor_name}")
    print(f"  Recipient B: {recipient_name} (ONLY {n_neurons} bias-free SwiGLU neurons, 0 grads, 0 labels on B!)")
    print("=" * 108)

    donor = TTLSandbox(donor_name)
    recipient = TTLSandbox(recipient_name)
    print(f"Loaded Donor A:     {donor.stats.total_params:,} params, {donor.num_layers}L, d={donor.hidden_size}")
    print(f"Loaded Recipient B: {recipient.stats.total_params:,} params, {recipient.num_layers}L, d={recipient.hidden_size}")

    for sb in (donor, recipient):
        try:
            with sb._no_backprop_guard():
                torch.tensor([1.0], requires_grad=True).backward()
            raise AssertionError("Guard failed!")
        except GradientForbiddenError:
            pass
    print("[Sandbox Guard] Verified: .backward() physically BLOCKED on both modern SwiGLU models.")

    rec_layer = recipient.num_layers - 1

    # 1. Baselines
    donor_ev = evaluate_kway(donor, test_x, test_y, ag["fmt"], ag["classes"])
    base_ev = evaluate_kway(recipient, test_x, test_y, ag["fmt"], ag["classes"])
    base_ppl = recipient.compute_perplexity(val_ppl_texts)
    print(f"Donor A Base | AG-News K-Way={donor_ev['acc_kway']:5.1f}% Top1={donor_ev['acc_top1']:5.1f}%")
    print(f"Recip B Base | AG-News K-Way={base_ev['acc_kway']:5.1f}% Top1={base_ev['acc_top1']:5.1f}% | WikiText-2 Val PPL={base_ppl:.3f}")

    # 2. Unsupervised layer selection & cross-architecture alignment (WikiText-2 + unlabeled prompts, 0 labels!)
    H_B_wt = recipient.collect_mlp_inputs(wt["anchors"], [rec_layer], position="last")[rec_layer]
    H_B_ag = recipient.collect_mlp_inputs(calib_prompts, [rec_layer], position="last")[rec_layer]
    H_B_all = np.vstack([H_B_wt, H_B_ag])

    H_A_wt_dict = donor.collect_mlp_inputs(wt["anchors"], donor_candidate_layers, position="last")
    H_A_ag_dict = donor.collect_mlp_inputs(calib_prompts, donor_candidate_layers, position="last")

    best_l_a, best_M, best_cos, best_r2, best_reg = donor_candidate_layers[0], None, -1e9, -1e9, 50.0
    layer_report = {}
    for l_a in donor_candidate_layers:
        H_A_all = np.vstack([H_A_wt_dict[l_a], H_A_ag_dict[l_a]])
        M_cand, reg_c, cv_cos, cv_r2 = fit_cross_arch_translator(H_B_all, H_A_all)
        layer_report[int(l_a)] = {"cv_cos": round(cv_cos, 4), "cv_r2": round(cv_r2, 4), "reg": reg_c}
        print(f"  [Unsup Align] Donor L{l_a:2d} (d={donor.hidden_size}) <-> Recip L{rec_layer:2d} (d={recipient.hidden_size}): "
              f"CV cos={cv_cos:.4f}, R^2={cv_r2:.4f} (reg={reg_c})")
        if cv_r2 > best_r2:
            best_l_a, best_M, best_cos, best_r2, best_reg = l_a, M_cand, cv_cos, cv_r2, reg_c
    print(f"  -> Selected Donor Layer {best_l_a} purely by unsupervised CV R^2 ({best_r2:.4f})")

    # 3. Donor-only 4-class subspace extraction + cross-arch pullback (0 labels on Recipient!)
    W_A, reg_a, cv_acc_a = fit_cv_multiclass_ridge(H_A_ag_dict[best_l_a], ag["calib_y"], K)
    W_B_trans = best_M @ W_A
    W_B_trans /= (np.linalg.norm(W_B_trans, axis=0, keepdims=True) + 1e-8)

    # Diagnostic oracle (Recipient's own labels, upper bound)
    W_B_oracle, _, _ = fit_cv_multiclass_ridge(H_B_ag, ag["calib_y"], K)
    per_cls_cos = [round(float(np.dot(W_B_trans[:, c], W_B_oracle[:, c])), 4) for c in range(K)]
    print(f"  [Donor L{best_l_a} CV={cv_acc_a}%] Pullback Subspace cos vs Recip Oracle: {per_cls_cos} (mean={np.mean(per_cls_cos):+.4f})")

    # 4. Find 5 quietest SwiGLU neurons on WikiText-2 train text
    X_neu_B = recipient.collect_mlp_inputs(wt["neutral_calib"], [rec_layer], position="all")[rec_layer]
    quiet_5, quiet_imp = recipient.find_quiet_mlp_units(wt["neutral_calib"], rec_layer, k=n_neurons)
    print(f"  [Isolate] Selected {n_neurons} quietest SwiGLU neurons in Layer {rec_layer}: "
          f"units {quiet_5.tolist()} (neutral impact={quiet_imp.round(4).tolist()})")

    # 5. Evaluate Random Control, TTL Cross-Arch (0 labels), and Same-Model Oracle
    rng = np.random.default_rng(99)
    W_rand = rng.standard_normal(W_B_trans.shape).astype(np.float32)
    W_rand /= np.linalg.norm(W_rand, axis=0, keepdims=True)

    modes_out = {}
    for mode_name, W_use in [
        ("random_control", W_rand),
        ("ttl_cross_arch", W_B_trans),
        ("ttl_same_model_oracle", W_B_oracle),
    ]:
        recipient.restore_snapshot("base")
        gates, ups, downs, diag = build_swiglu_biasfree_kv_circuit(
            recipient, W_use, H_B_ag, X_neu_B, calib_prompts, ag["classes"],
            target_mode_logit=10.0, target_cls_logit=7.5,
        )
        rec = recipient.apply_swiglu_kv_patch(
            rec_layer, quiet_5, gates, ups, downs, description=f"{dir_key} {mode_name} (5 SwiGLU neurons)"
        )
        ev = evaluate_kway(recipient, test_x, test_y, ag["fmt"], ag["classes"])
        ppl = recipient.compute_perplexity(val_ppl_texts)
        ppl_d = round(ppl - base_ppl, 4)
        print(f"  {mode_name:<22} | AG-News={ev['acc_kway']:5.1f}% Top1={ev['acc_top1']:5.1f}% | "
              f"WT2 PPL={ppl:6.3f} ({ppl_d:+.3f}) | weights={rec.weights_touched:,} ({recipient.stats.pct_weights_touched:.5f}%) | "
              f"gap={diag['unlabeled_gap_to_top1']}, gate={diag['task_gate_mean']}/{diag['neu_gate_p995']}, u_std={diag['u_task_std']}")
        modes_out[mode_name] = {
            "eval": ev,
            "wikitext2_ppl": round(ppl, 4),
            "ppl_delta": ppl_d,
            "weights_touched": rec.weights_touched,
            "pct_weights": round(recipient.stats.pct_weights_touched, 5),
            "diag": diag,
        }

    return {
        "direction": dir_key,
        "donor_model": donor_name,
        "donor_hidden_size": donor.hidden_size,
        "recipient_model": recipient_name,
        "recipient_hidden_size": recipient.hidden_size,
        "test_n": len(test_x),
        "ppl_n": len(val_ppl_texts),
        "selected_donor_layer": int(best_l_a),
        "recipient_layer": int(rec_layer),
        "neurons_edited": n_neurons,
        "quiet_units": quiet_5.tolist(),
        "unsup_layer_alignment": layer_report,
        "best_unsup_cv_cos": round(best_cos, 4),
        "best_unsup_cv_r2": round(best_r2, 4),
        "per_class_cos_vs_oracle": per_cls_cos,
        "mean_cos_vs_oracle": round(float(np.mean(per_cls_cos)), 4),
        "donor_base": {**donor_ev, "donor_cv_acc": cv_acc_a},
        "recipient_base": {**base_ev, "wikitext2_ppl": round(base_ppl, 4)},
        **modes_out,
        "wall_time_s": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", choices=["all", "qwen2smol", "smol2qwen"], default="all")
    parser.add_argument("--test-n", type=int, default=200)
    parser.add_argument("--ppl-n", type=int, default=30)
    args = parser.parse_args()

    data = load_public_benchmarks()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "test_swiglu_modern_results.json")
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            payload = json.load(f)
    else:
        payload = {
            "experiment": "Test D — Modern Bias-Free SwiGLU + RMSNorm Bidirectional Transfer (Qwen2.5-0.5B <-> SmolLM2-135M)",
            "directions": {},
        }
    payload["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if args.dir in ("all", "qwen2smol"):
        res = run_direction(
            dir_key="qwen2smol",
            donor_name="Qwen/Qwen2.5-0.5B",
            donor_candidate_layers=[16, 19, 21, 23],
            recipient_name="HuggingFaceTB/SmolLM2-135M",
            data=data,
            test_n=args.test_n,
            ppl_n=args.ppl_n,
        )
        payload["directions"]["qwen2smol"] = res
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved qwen2smol results to {out_path}")

    if args.dir in ("all", "smol2qwen"):
        res = run_direction(
            dir_key="smol2qwen",
            donor_name="HuggingFaceTB/SmolLM2-135M-Instruct",
            donor_candidate_layers=[20, 24, 27, 29],
            recipient_name="Qwen/Qwen2.5-0.5B",
            data=data,
            test_n=args.test_n,
            ppl_n=args.ppl_n,
        )
        payload["directions"]["smol2qwen"] = res
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved smol2qwen results to {out_path}")


if __name__ == "__main__":
    main()
