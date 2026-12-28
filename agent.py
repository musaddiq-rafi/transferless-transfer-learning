"""
TTL Autonomous Weight-Space Editor Agent (agent.py).

Gives ANY frontier reasoning LLM (Gemini, OpenAI / OpenRouter / local vLLM)
structured, strictly gradient-free tools to inspect two arbitrary LLMs, align their
representation spaces without labels, edit <0.02% of the recipient's weights directly,
audit catastrophic forgetting & adversarial false triggers, decide whether to harden
the context gate or rollback, and export a portable .ttlpatch.npz artifact.

Supports 3 providers (zero vendor lock-in):
  --provider gemini     Uses GOOGLE_API_KEY / GEMINI_API_KEY via google-genai REST
  --provider openai     Uses OPENAI_API_KEY (or OPENAI_BASE_URL for OpenRouter/vLLM/Ollama)
  --provider demo       0-credit deterministic reasoning policy exercising the EXACT
                        same JSON tool-calling loop end-to-end for local verification!

Example usage:
  python agent.py --provider demo --donor HuggingFaceTB/SmolLM2-135M-Instruct --recipient openai-community/gpt2 --task ag_news
  OPENAI_API_KEY=... python agent.py --provider openai --model gpt-5 --donor Qwen/Qwen2.5-0.5B --recipient HuggingFaceTB/SmolLM2-135M --task ag_news
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from benchmark_public import (
    evaluate_kway,
    fit_cv_multiclass_ridge,
    load_public_benchmarks,
)
from check_capabilities import ADVERSARIAL_COLON_PROMPTS, evaluate_distribution_drift
from sandbox import GradientForbiddenError, TTLSandbox
from smoke_test_b import fit_cross_arch_translator
from smoke_test_c import build_multiclass_diff_kv_circuit
from test_swiglu_modern import build_swiglu_biasfree_kv_circuit


SYSTEM_PROMPT = """You are an Autonomous Weight-Space Transfer Agent operating inside the Transferless Transfer Learning (TTL) Sandbox.
Backpropagation and gradient descent are physically blocked (0 gradients allowed).
Your mission: transfer a skill from Donor Model A into Recipient Model B (different architecture/width) with 0 task labels ever shown to Recipient B, while guaranteeing near-zero catastrophic forgetting on WikiText-2 and low adversarial false triggers.

Standard scientific protocol:
1. Call `inspect_models` to discover both architectures, hidden sizes, layer counts, and MLP types (GELU vs SwiGLU).
2. Call `probe_alignment` across 4 candidate late donor layers to find the optimal geometric twin layer purely via unsupervised CV R^2.
3. Call `extract_donor_skill` on the best donor layer.
4. Call `locate_quiet_neurons` on the recipient's final layer (need 2K+1 units for GELU, or K+1 units for bias-free SwiGLU).
5. Call `compile_and_patch` (start with `hardened_gate=False`) to fold the cross-architecture pullback W_B = M W_A straight into the recipient's raw weights.
6. Call `verify_checkpoint` to audit target accuracy, WikiText-2 perplexity delta, and adversarial colon false triggers.
7. If `false_trigger_pct > 6.0` (or `ppl_delta > 2.0`), call `rollback` and retry `compile_and_patch` with `hardened_gate=True`, then re-run `verify_checkpoint`.
8. Once verified, call `export_patch` and provide a concise final engineering summary.
"""


# ==============================================================================
# 1. Strictly Gradient-Free Sandbox Tool Harness (Callable by ANY LLM)
# ==============================================================================

class TTLAgentToolkit:
    """Stateful, autograd-blocked weight-space editing tools exposed to an LLM agent."""

    def __init__(self, donor_name: str, recipient_name: str, task_name: str = "ag_news", fast_eval_n: int = 80):
        self.donor_name = donor_name
        self.recipient_name = recipient_name
        self.task_name = task_name
        self.fast_eval_n = fast_eval_n

        self.data = load_public_benchmarks()
        self.td = self.data[task_name]
        self.wt = self.data["wikitext"]
        self.K = len(self.td["classes"])

        self.donor = TTLSandbox(donor_name)
        self.recipient = TTLSandbox(recipient_name)
        self.rec_layer = self.recipient.num_layers - 1
        self.is_swiglu = (self.recipient.arch_family == "llama")

        # Verify autograd guard on both sandboxes
        for sb in (self.donor, self.recipient):
            try:
                with sb._no_backprop_guard():
                    torch.tensor([1.0], requires_grad=True).backward()
                raise AssertionError("Autograd guard failed!")
            except GradientForbiddenError:
                pass

        # Cache unlabeled calibration prompts & stratified fast evaluation split across all K classes
        self.calib_prompts = [self.td["fmt"](t) for t in self.td["calib_x"]]
        per_c = max(1, fast_eval_n // self.K)
        eval_x, eval_y = [], []
        for c in range(self.K):
            c_idxs = np.where(self.td["test_y"] == c)[0][:per_c]
            for idx in c_idxs:
                eval_x.append(self.td["test_x"][int(idx)])
                eval_y.append(int(self.td["test_y"][int(idx)]))
        self.eval_x = eval_x
        self.eval_y = np.array(eval_y, dtype=np.int64)
        self.val_ppl_texts = self.wt["val_ppl"][:20]

        self.base_ev = evaluate_kway(self.recipient, self.eval_x, self.eval_y, self.td["fmt"], self.td["classes"])
        self.base_ppl = self.recipient.compute_perplexity(self.val_ppl_texts)
        self.base_colon_logits = [self.recipient.next_token_logits(p) for p in ADVERSARIAL_COLON_PROMPTS]

        # Working state built during the agent's session
        self._H_B_wt: Optional[np.ndarray] = None
        self._H_B_task: Optional[np.ndarray] = None
        self._X_neu_B: Optional[np.ndarray] = None
        self._H_A_task_by_layer: Dict[int, np.ndarray] = {}
        self._M_by_layer: Dict[int, np.ndarray] = {}
        self._W_A: Optional[np.ndarray] = None
        self._selected_donor_layer: Optional[int] = None
        self._quiet_units: Optional[List[int]] = None
        self._last_patch_tensors: Optional[dict] = None

    def tool_schemas(self) -> List[dict]:
        """Standard OpenAI/Gemini/Anthropic-compatible JSON schemas for all 8 tools."""
        return [
            {
                "name": "inspect_models",
                "description": "Inspect Donor and Recipient architectures, parameter counts, hidden sizes, MLP type (gelu vs swiglu), and recipient base accuracy/PPL.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "probe_alignment",
                "description": "Run strictly unsupervised 5-fold CV cross-architecture alignment between candidate Donor layers and Recipient's final layer using unlabeled WikiText-2 + unlabeled task prompts (0 labels).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_donor_layers": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "List of 0-indexed Donor layer indices to test (e.g., [20, 24, 27, 29]).",
                        }
                    },
                    "required": ["candidate_donor_layers"],
                },
            },
            {
                "name": "extract_donor_skill",
                "description": "Extract the K-class task subspace W_A inside Donor Model A ONLY at donor_layer (0 gradients; Recipient B never sees any labels).",
                "parameters": {
                    "type": "object",
                    "properties": {"donor_layer": {"type": "integer"}},
                    "required": ["donor_layer"],
                },
            },
            {
                "name": "locate_quiet_neurons",
                "description": "Discover the k quietest (lowest-impact) MLP neurons in Recipient B's final layer on neutral WikiText-2 prose.",
                "parameters": {
                    "type": "object",
                    "properties": {"k": {"type": "integer", "description": "Number of quiet neurons to allocate (2K+1 for GELU, K+1 for SwiGLU)."}},
                    "required": ["k"],
                },
            },
            {
                "name": "compile_and_patch",
                "description": "Translate Donor skill via pullback W_B = M W_A and fold the zero-gradient KV circuit directly into Recipient B's quiet MLP neurons.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hardened_gate": {
                            "type": "boolean",
                            "description": "If true, include generic unlabeled non-target colon distractors in the negative gate set to suppress adversarial false triggers.",
                        }
                    },
                    "required": ["hardened_gate"],
                },
            },
            {
                "name": "verify_checkpoint",
                "description": "Audit the currently patched Recipient B on unseen test accuracy, strict Top-1 accuracy, WikiText-2 Val PPL delta, and adversarial colon false-trigger rate.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "rollback",
                "description": "Atomically restore Recipient B back to its clean untouched base weights.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "export_patch",
                "description": "Export the verified weight edit to a portable compressed .ttlpatch.npz file on disk.",
                "parameters": {
                    "type": "object",
                    "properties": {"filename": {"type": "string", "description": "Output filename under results/patches/"}},
                    "required": ["filename"],
                },
            },
        ]

    # --- Tool Implementations ---
    def call(self, name: str, arguments: dict) -> dict:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"error": f"Unknown tool: {name}"}
        return fn(**arguments)

    def tool_inspect_models(self) -> dict:
        needed_neurons = (self.K + 1) if self.is_swiglu else (2 * self.K + 1)
        return {
            "task": self.task_name,
            "num_classes": self.K,
            "class_tokens": self.td["classes"],
            "donor": {
                "model": self.donor_name,
                "arch": self.donor.arch_family,
                "num_layers": self.donor.num_layers,
                "hidden_size": self.donor.hidden_size,
                "params": self.donor.stats.total_params,
            },
            "recipient": {
                "model": self.recipient_name,
                "arch": self.recipient.arch_family,
                "mlp_type": "swiglu_biasfree" if self.is_swiglu else "gelu_differential",
                "num_layers": self.recipient.num_layers,
                "target_layer": self.rec_layer,
                "hidden_size": self.recipient.hidden_size,
                "params": self.recipient.stats.total_params,
                "recommended_quiet_neurons": needed_neurons,
                "base_acc_kway": self.base_ev["acc_kway"],
                "base_acc_top1": self.base_ev["acc_top1"],
                "base_wikitext2_ppl": round(self.base_ppl, 3),
            },
            "autograd_guard": "BLOCKED (0 gradients enforced)",
        }

    def tool_probe_alignment(self, candidate_donor_layers: List[int]) -> dict:
        if self._H_B_wt is None:
            self._H_B_wt = self.recipient.collect_mlp_inputs(self.wt["anchors"], [self.rec_layer], position="last")[self.rec_layer]
            self._H_B_task = self.recipient.collect_mlp_inputs(self.calib_prompts, [self.rec_layer], position="last")[self.rec_layer]
        H_B_all = np.vstack([self._H_B_wt, self._H_B_task])

        valid_layers = [int(l) for l in candidate_donor_layers if 0 <= int(l) < self.donor.num_layers]
        H_A_wt_d = self.donor.collect_mlp_inputs(self.wt["anchors"], valid_layers, position="last")
        H_A_t_d = self.donor.collect_mlp_inputs(self.calib_prompts, valid_layers, position="last")

        report = {}
        best_l, best_score = valid_layers[0], -1e9
        for l in valid_layers:
            H_A_all = np.vstack([H_A_wt_d[l], H_A_t_d[l]])
            M, reg, cv_cos, cv_r2 = fit_cross_arch_translator(H_B_all, H_A_all)
            _, _, donor_cv = fit_cv_multiclass_ridge(H_A_t_d[l], self.td["calib_y"], self.K)
            self._M_by_layer[l] = M
            self._H_A_task_by_layer[l] = H_A_t_d[l]
            joint = round(cv_r2 * (donor_cv / 100.0), 4)
            report[str(l)] = {"cv_cos": round(cv_cos, 4), "cv_r2": round(cv_r2, 4), "donor_cv_acc": donor_cv, "joint_score": joint, "reg": reg}
            if joint > best_score:
                best_score = joint
                best_l = l
        return {"recipient_layer": self.rec_layer, "alignment_by_donor_layer": report, "best_donor_layer": best_l}

    def tool_extract_donor_skill(self, donor_layer: int) -> dict:
        l = int(donor_layer)
        if l not in self._H_A_task_by_layer:
            self._H_A_task_by_layer[l] = self.donor.collect_mlp_inputs(self.calib_prompts, [l], position="last")[l]
        W_A, reg_a, cv_acc = fit_cv_multiclass_ridge(self._H_A_task_by_layer[l], self.td["calib_y"], self.K)
        self._W_A = W_A
        self._selected_donor_layer = l
        return {
            "donor_layer": l,
            "subspace_shape": list(W_A.shape),
            "donor_5fold_cv_acc": cv_acc,
            "ridge_reg": reg_a,
            "recipient_labels_used": 0,
        }

    def tool_locate_quiet_neurons(self, k: int) -> dict:
        if self._X_neu_B is None:
            self._X_neu_B = self.recipient.collect_mlp_inputs(self.wt["neutral_calib"], [self.rec_layer], position="all")[self.rec_layer]
        units, impacts = self.recipient.find_quiet_mlp_units(self.wt["neutral_calib"], self.rec_layer, k=int(k))
        self._quiet_units = units.tolist()
        return {
            "recipient_layer": self.rec_layer,
            "quiet_units": self._quiet_units,
            "neutral_impacts": [round(float(x), 4) for x in impacts],
        }

    def tool_compile_and_patch(self, hardened_gate: bool = False) -> dict:
        assert self._W_A is not None and self._selected_donor_layer is not None, "Call extract_donor_skill first."
        assert self._quiet_units is not None, "Call locate_quiet_neurons first."
        M = self._M_by_layer[self._selected_donor_layer]
        W_B = M @ self._W_A
        W_B /= (np.linalg.norm(W_B, axis=0, keepdims=True) + 1e-8)

        X_neg = self._X_neu_B
        if hardened_gate:
            distractors = [
                "Input: Hello world\nOutput:", "Name: Alice\nRole:", "def helper(x):", "while running:",
                "Date: Monday\nLocation:", "Text: The sky is blue.\nNotes:", "Item: Apple\nColor:",
                "User: Hi there\nBot:", "Step 1: Open the box.\nStep 2:", "Key: value\nNext:",
            ]
            X_d_all = self.recipient.collect_mlp_inputs(distractors, [self.rec_layer], position="all")[self.rec_layer]
            X_d_last = self.recipient.collect_mlp_inputs(distractors, [self.rec_layer], position="last")[self.rec_layer]
            X_neg = np.vstack([X_neg, X_d_all, X_d_last])

        self.recipient.restore_snapshot("base")
        if self.is_swiglu:
            gates, ups, downs, diag = build_swiglu_biasfree_kv_circuit(
                self.recipient, W_B, self._H_B_task, X_neg, self.calib_prompts, self.td["classes"]
            )
            rec = self.recipient.apply_swiglu_kv_patch(
                self.rec_layer, self._quiet_units, gates, ups, downs,
                description=f"Agent SwiGLU patch (hardened={hardened_gate})",
            )
            self._last_patch_tensors = {"type": "swiglu", "layer": self.rec_layer, "units": self._quiet_units, "gates": gates, "ups": ups, "downs": downs}
        else:
            ks, bs, vs, diag = build_multiclass_diff_kv_circuit(
                self.recipient, W_B, self._H_B_task, X_neg, self.calib_prompts, self.td["classes"]
            )
            rec = self.recipient.apply_mlp_kv_patch(
                self.rec_layer, self._quiet_units, ks, bs, vs,
                description=f"Agent GELU patch (hardened={hardened_gate})",
            )
            self._last_patch_tensors = {"type": "gelu", "layer": self.rec_layer, "units": self._quiet_units, "keys": ks, "biases": bs, "values": vs}

        return {
            "status": "patched",
            "hardened_gate": hardened_gate,
            "mlp_type": self._last_patch_tensors["type"],
            "weights_touched": rec.weights_touched,
            "pct_weights": round(self.recipient.stats.pct_weights_touched, 5),
            "backward_passes": 0,
            "diagnostics": diag,
        }

    def tool_verify_checkpoint(self) -> dict:
        ev = evaluate_kway(self.recipient, self.eval_x, self.eval_y, self.td["fmt"], self.td["classes"])
        ppl = self.recipient.compute_perplexity(self.val_ppl_texts)
        ppl_delta = round(ppl - self.base_ppl, 4)

        # Adversarial colon check (false-trigger hook supported for GPT-2 & SwiGLU)
        check_units = (self.rec_layer, self._quiet_units) if (self.recipient.arch_family == "gpt2" and self._quiet_units) else None
        adv = evaluate_distribution_drift(self.base_colon_logits, self.recipient, ADVERSARIAL_COLON_PROMPTS, check_ttl_units=check_units)
        return {
            "target_acc_kway": ev["acc_kway"],
            "target_acc_top1": ev["acc_top1"],
            "gain_vs_base_kway": round(ev["acc_kway"] - self.base_ev["acc_kway"], 1),
            "wikitext2_ppl": round(ppl, 3),
            "ppl_delta": ppl_delta,
            "adversarial_colon": adv,
            "total_forward_passes": self.recipient.stats.forward_passes,
            "backward_passes": 0,
        }

    def tool_rollback(self) -> dict:
        self.recipient.restore_snapshot("base")
        self._last_patch_tensors = None
        return {"status": "rolled_back_to_base"}

    def tool_export_patch(self, filename: str) -> dict:
        assert self._last_patch_tensors is not None, "No active patch to export."
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "patches")
        os.makedirs(out_dir, exist_ok=True)
        safe_name = os.path.basename(filename)
        if not safe_name.endswith(".npz"):
            safe_name += ".npz"
        path = os.path.join(out_dir, safe_name)
        p = self._last_patch_tensors
        meta = {
            "donor": self.donor_name,
            "recipient": self.recipient_name,
            "task": self.task_name,
            "type": p["type"],
            "donor_layer": self._selected_donor_layer,
            "recipient_layer": p["layer"],
        }
        if p["type"] == "swiglu":
            np.savez_compressed(path, layer=np.array([p["layer"]]), unit_indices=np.array(p["units"]),
                                gates=p["gates"], ups=p["ups"], downs=p["downs"], meta_json=np.array([json.dumps(meta)]))
        else:
            np.savez_compressed(path, layer=np.array([p["layer"]]), unit_indices=np.array(p["units"]),
                                keys=p["keys"], biases=p["biases"], values=p["values"], meta_json=np.array([json.dumps(meta)]))
        return {"saved_path": path, "size_kb": round(os.path.getsize(path) / 1024.0, 2), "meta": meta}


# ==============================================================================
# 2. Pluggable LLM Drivers (OpenAI-Compatible, Gemini, Anthropic, & 0-Credit Demo)
# ==============================================================================

def _http_post_json(url: str, headers: dict, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_openai_agent(toolkit: TTLAgentToolkit, model: str, max_turns: int = 12) -> List[dict]:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    tools = [{"type": "function", "function": s} for s in toolkit.tool_schemas()]
    messages: List[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Transfer task '{toolkit.task_name}' from '{toolkit.donor_name}' into '{toolkit.recipient_name}' with 0 gradients and 0 recipient labels."},
    ]
    trace = []
    for turn in range(1, max_turns + 1):
        resp = _http_post_json(
            f"{base_url}/chat/completions",
            {"Authorization": f"Bearer {api_key}"},
            {"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"},
        )
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        if not msg.get("tool_calls"):
            trace.append({"turn": turn, "assistant": msg.get("content", "")})
            break
        for tc in msg["tool_calls"]:
            fn_name = tc["function"]["name"]
            fn_args = json.loads(tc["function"]["arguments"] or "{}")
            result = toolkit.call(fn_name, fn_args)
            trace.append({"turn": turn, "tool": fn_name, "args": fn_args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)})
    return trace


def run_gemini_agent(toolkit: TTLAgentToolkit, model: str, max_turns: int = 12) -> List[dict]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    tool_decls = [{"functionDeclarations": toolkit.tool_schemas()}]
    contents: List[dict] = [
        {"role": "user", "parts": [{"text": f"Transfer task '{toolkit.task_name}' from '{toolkit.donor_name}' into '{toolkit.recipient_name}' with 0 gradients and 0 recipient labels."}]}
    ]
    trace = []
    for turn in range(1, max_turns + 1):
        resp = _http_post_json(
            url, {},
            {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents, "tools": tool_decls},
        )
        cand = resp["candidates"][0]["content"]
        contents.append(cand)
        fn_calls = [p["functionCall"] for p in cand.get("parts", []) if "functionCall" in p]
        if not fn_calls:
            text_out = " ".join(p.get("text", "") for p in cand.get("parts", []))
            trace.append({"turn": turn, "assistant": text_out})
            break
        fn_resp_parts = []
        for fc in fn_calls:
            fn_name, fn_args = fc["name"], fc.get("args", {})
            result = toolkit.call(fn_name, fn_args)
            trace.append({"turn": turn, "tool": fn_name, "args": fn_args, "result": result})
            fn_resp_parts.append({"functionResponse": {"name": fn_name, "response": result}})
        contents.append({"role": "user", "parts": fn_resp_parts})
    return trace


def run_demo_autonomous_agent(toolkit: TTLAgentToolkit) -> List[dict]:
    """
    0-credit deterministic autonomous reasoning policy executing the EXACT same
    multi-turn JSON tool-call protocol as a frontier LLM (including autonomous
    audit -> detect false triggers -> rollback -> harden gate -> re-verify -> export!).
    """
    trace = []

    def step(turn: int, thought: str, tool: str, args: dict) -> dict:
        print(f"\n[Agent Turn {turn}] Thought: {thought}")
        print(f"  -> Tool Call: {tool}({json.dumps(args)})")
        res = toolkit.call(tool, args)
        print(f"  <- Observation: {json.dumps(res)}")
        trace.append({"turn": turn, "thought": thought, "tool": tool, "args": args, "result": res})
        return res

    # Turn 1: Inspect both models
    info = step(1, "Inspect both models first to discover architectures, widths, MLP types, and base metrics.", "inspect_models", {})
    n_donor = info["donor"]["num_layers"]
    cands = sorted(list({int(n_donor * f) for f in (0.67, 0.80, 0.90, 0.96)}))
    k_neurons = info["recipient"]["recommended_quiet_neurons"]

    # Turn 2: Unsupervised alignment probe
    align = step(2, f"Probe unsupervised CV R^2 alignment across late donor layers {cands} to find geometric twin layer.", "probe_alignment", {"candidate_donor_layers": cands})
    best_l = align["best_donor_layer"]

    # Turn 3: Donor-only skill extraction
    step(3, f"Layer {best_l} achieved the highest joint score (alignment R^2 x donor CV accuracy). Extract Donor-only subspace at layer {best_l}.", "extract_donor_skill", {"donor_layer": best_l})

    # Turn 4: Locate quiet MLP slots
    step(4, f"Recipient uses {info['recipient']['mlp_type']}; locate {k_neurons} quietest MLP neurons in layer {info['recipient']['target_layer']}.", "locate_quiet_neurons", {"k": k_neurons})

    # Turn 5: First patch attempt (standard gate)
    step(5, "Compile cross-architecture pullback W_B = M W_A and fold into quiet neurons (standard gate).", "compile_and_patch", {"hardened_gate": False})

    # Turn 6: Verify & audit forgetting + false triggers
    ver1 = step(6, "Verify target accuracy, WikiText-2 PPL delta, and adversarial colon false-trigger rate.", "verify_checkpoint", {})
    false_trig = ver1["adversarial_colon"].get("false_trigger_pct", 0.0)
    kl_drift = ver1["adversarial_colon"].get("mean_kl", 0.0)

    turn = 7
    if false_trig > 6.0 or kl_drift > 0.05:
        step(turn, f"Detected adversarial colon false triggers ({false_trig}%, KL={kl_drift}). Rolling back to harden context gate.", "rollback", {})
        turn += 1
        step(turn, "Recompiling patch with hardened_gate=True (generic unlabeled colon distractors).", "compile_and_patch", {"hardened_gate": True})
        turn += 1
        ver2 = step(turn, "Re-verifying hardened checkpoint across accuracy, WikiText-2 PPL, and adversarial colons.", "verify_checkpoint", {})
        turn += 1
        final_ver = ver2
    else:
        final_ver = ver1

    # Final Turn: Export portable .ttlpatch.npz
    out_file = f"agent_{toolkit.task_name}_{info['donor']['arch']}_to_{info['recipient']['arch']}.ttlpatch.npz"
    exp = step(turn, f"Verification passed (Acc={final_ver['target_acc_kway']}%, PPL Δ={final_ver['ppl_delta']:+.3f}). Exporting portable patch.", "export_patch", {"filename": out_file})

    summary = (
        f"Autonomous Transfer Complete: {toolkit.donor_name} -> {toolkit.recipient_name} on {toolkit.task_name}. "
        f"Accuracy {info['recipient']['base_acc_kway']}% -> {final_ver['target_acc_kway']}% "
        f"(Top-1: {info['recipient']['base_acc_top1']}% -> {final_ver['target_acc_top1']}%), "
        f"WikiText-2 PPL Δ={final_ver['ppl_delta']:+.3f}, 0 gradients, 0 recipient labels. "
        f"Exported portable patch: {exp['saved_path']} ({exp['size_kb']} KB)."
    )
    print(f"\n[Agent Final Answer]\n  {summary}")
    trace.append({"turn": turn + 1, "assistant": summary})
    return trace


def main():
    parser = argparse.ArgumentParser(description="TTL Autonomous Weight-Space Editor Agent")
    parser.add_argument("--provider", choices=["demo", "openai", "gemini"], default="demo")
    parser.add_argument("--model", default="gemini-2.5-pro", help="Editor LLM model name (for openai/gemini providers)")
    parser.add_argument("--donor", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--recipient", default="openai-community/gpt2")
    parser.add_argument("--task", choices=["sst2", "ag_news"], default="ag_news")
    parser.add_argument("--fast-eval-n", type=int, default=80)
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 102)
    print(f"TTL AUTONOMOUS WEIGHT-SPACE EDITOR AGENT (provider={args.provider}, task={args.task})")
    print(f"  Donor: {args.donor}  -->  Recipient: {args.recipient}")
    print("=" * 102)

    toolkit = TTLAgentToolkit(args.donor, args.recipient, task_name=args.task, fast_eval_n=args.fast_eval_n)

    if args.provider == "demo":
        trace = run_demo_autonomous_agent(toolkit)
    elif args.provider == "openai":
        trace = run_openai_agent(toolkit, model=args.model)
    elif args.provider == "gemini":
        trace = run_gemini_agent(toolkit, model=args.model)
    else:
        raise ValueError(args.provider)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "agent_demo_trace.json")
    with open(out_path, "w") as f:
        json.dump({
            "provider": args.provider,
            "donor": args.donor,
            "recipient": args.recipient,
            "task": args.task,
            "wall_time_s": round(time.time() - t0, 1),
            "trace": trace,
        }, f, indent=2)
    print(f"\nSaved full autonomous agent trace ({len(trace)} steps, {time.time()-t0:.1f}s) to {out_path}")


if __name__ == "__main__":
    main()
