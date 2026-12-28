"""
Transferless Transfer Learning (TTL) — Strictly Gradient-Free Weight-Space Sandbox.

Enforces the core rule of Transferless Transfer Learning:
  - NO backpropagation (torch.Tensor.backward is physically blocked inside the sandbox)
  - NO optimizers / gradient tracking (all parameters frozen with requires_grad=False)
  - Strict accounting of forward passes and exact number of weights edited
  - Atomic snapshots and rollback (like git for neural network weights)
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class GradientForbiddenError(RuntimeError):
    """Raised if any code attempts to run backpropagation inside the TTL sandbox."""


def _blocked_backward(*args, **kwargs):
    raise GradientForbiddenError(
        "Backpropagation (.backward()) is strictly forbidden inside the TTL Sandbox!"
    )


@dataclass
class EditRecord:
    description: str
    layer: int
    param_names: List[str]
    weights_touched: int


@dataclass
class SandboxStats:
    total_params: int
    forward_passes: int = 0
    backward_passes: int = 0
    edits: List[EditRecord] = field(default_factory=list)

    @property
    def total_weights_touched(self) -> int:
        return sum(e.weights_touched for e in self.edits)

    @property
    def pct_weights_touched(self) -> float:
        return 100.0 * self.total_weights_touched / max(1, self.total_params)


class TTLSandbox:
    """Strictly gradient-free inspection and weight-editing sandbox for HuggingFace LLMs."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32
        ).to(device)
        self.model.eval()

        # Freeze every parameter so autograd cannot accumulate gradients.
        for p in self.model.parameters():
            p.requires_grad_(False)

        total_params = sum(p.numel() for p in self.model.parameters())
        self.stats = SandboxStats(total_params=total_params)
        self._snapshots: Dict[str, Dict[str, torch.Tensor]] = {}
        self.save_snapshot("base")

    @contextmanager
    def _no_backprop_guard(self):
        """Hard-block autograd and .backward() during any sandbox operation."""
        orig_backward = torch.Tensor.backward
        torch.Tensor.backward = _blocked_backward
        try:
            with torch.no_grad():
                yield
        finally:
            torch.Tensor.backward = orig_backward

    # ------------------------------------------------------------------
    # Architecture helpers (GPT-2, GPT-NeoX / Pythia, Llama / SmolLM / Qwen)
    # ------------------------------------------------------------------
    @property
    def arch_family(self) -> str:
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return "gpt2"
        if hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            return "gpt_neox"
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return "llama"
        raise ValueError(f"Unsupported architecture for model: {self.model_name}")

    @property
    def is_gpt2(self) -> bool:
        return self.arch_family == "gpt2"

    @property
    def num_layers(self) -> int:
        fam = self.arch_family
        if fam == "gpt2":
            return len(self.model.transformer.h)
        if fam == "gpt_neox":
            return len(self.model.gpt_neox.layers)
        return len(self.model.model.layers)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    def get_mlp_module(self, layer: int):
        fam = self.arch_family
        if fam == "gpt2":
            return self.model.transformer.h[layer].mlp
        if fam == "gpt_neox":
            return self.model.gpt_neox.layers[layer].mlp
        return self.model.model.layers[layer].mlp

    def get_lm_head_weight(self) -> torch.Tensor:
        return self.model.get_output_embeddings().weight.detach()  # (vocab, d)

    def get_final_norm_weight(self) -> torch.Tensor:
        fam = self.arch_family
        if fam == "gpt2":
            return self.model.transformer.ln_f.weight.detach()
        if fam == "gpt_neox":
            return self.model.gpt_neox.final_layer_norm.weight.detach()
        return self.model.model.norm.weight.detach()

    # ------------------------------------------------------------------
    # Snapshots & rollback
    # ------------------------------------------------------------------
    def save_snapshot(self, name: str) -> None:
        self._snapshots[name] = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }

    def restore_snapshot(self, name: str) -> None:
        self.model.load_state_dict(self._snapshots[name])
        if name == "base":
            self.stats.edits.clear()

    # ------------------------------------------------------------------
    # Primitive 1: Forward-only inspection & activation capture
    # ------------------------------------------------------------------
    def collect_mlp_inputs(
        self,
        texts: Sequence[str],
        layers: Sequence[int],
        position: str = "last",  # "last" or "all"
    ) -> Dict[int, np.ndarray]:
        """
        Capture the exact input tensor entering each specified layer's MLP
        (i.e. post-LayerNorm) using forward passes ONLY.
        """
        captured: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
        hooks = []

        def make_hook(layer_idx: int):
            def hook_fn(_module, inputs, _output):
                x = inputs[0].detach().cpu().numpy()  # (1, seq, d)
                if position == "last":
                    captured[layer_idx].append(x[0, -1, :])
                else:
                    # Skip position 0 (BOS/first token noise) when collecting all tokens
                    start = 1 if x.shape[1] > 1 else 0
                    captured[layer_idx].append(x[0, start:, :])
            return hook_fn

        for l in layers:
            hooks.append(self.get_mlp_module(l).register_forward_hook(make_hook(l)))

        try:
            with self._no_backprop_guard():
                for text in texts:
                    enc = self.tokenizer(text, return_tensors="pt").to(self.device)
                    _ = self.model(**enc)
                    self.stats.forward_passes += 1
        finally:
            for h in hooks:
                h.remove()

        out: Dict[int, np.ndarray] = {}
        for l in layers:
            if position == "last":
                out[l] = np.stack(captured[l], axis=0)  # (N, d)
            else:
                out[l] = np.concatenate(captured[l], axis=0)  # (M_tokens, d)
        return out

    def measure_final_residual_std(self, texts: Sequence[str]) -> float:
        """Measure median std of the residual stream entering the final norm (forward-only)."""
        fam = self.arch_family
        if fam == "gpt2":
            norm_mod = self.model.transformer.ln_f
        elif fam == "gpt_neox":
            norm_mod = self.model.gpt_neox.final_layer_norm
        else:
            norm_mod = self.model.model.norm

        stds: List[float] = []

        def hook_fn(_m, inputs, _out):
            x = inputs[0].detach().cpu().numpy()[0, -1, :]
            stds.append(float(np.std(x)))

        h = norm_mod.register_forward_hook(hook_fn)
        try:
            with self._no_backprop_guard():
                for text in texts:
                    enc = self.tokenizer(text, return_tensors="pt").to(self.device)
                    _ = self.model(**enc)
                    self.stats.forward_passes += 1
        finally:
            h.remove()
        return float(np.median(stds))

    def measure_final_residual_rms(self, texts: Sequence[str]) -> float:
        """Measure median RMS sqrt(mean(x^2)) of the residual stream entering final RMSNorm (forward-only)."""
        fam = self.arch_family
        if fam == "gpt2":
            norm_mod = self.model.transformer.ln_f
        elif fam == "gpt_neox":
            norm_mod = self.model.gpt_neox.final_layer_norm
        else:
            norm_mod = self.model.model.norm

        rmss: List[float] = []

        def hook_fn(_m, inputs, _out):
            x = inputs[0].detach().cpu().numpy()[0, -1, :]
            rmss.append(float(np.sqrt(np.mean(x ** 2) + 1e-8)))

        h = norm_mod.register_forward_hook(hook_fn)
        try:
            with self._no_backprop_guard():
                for text in texts:
                    enc = self.tokenizer(text, return_tensors="pt").to(self.device)
                    _ = self.model(**enc)
                    self.stats.forward_passes += 1
        finally:
            h.remove()
        return float(np.median(rmss))

    def find_quiet_mlp_units(
        self,
        neutral_texts: Sequence[str],
        layer: int,
        k: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find the k quietest (lowest mean absolute post-activation * output norm)
        MLP neurons on neutral English text so we can write into them safely.
        """
        mlp = self.get_mlp_module(layer)
        fam = self.arch_family
        act_sums = None
        token_count = 0

        def hook_fn(_module, inputs, _output):
            nonlocal act_sums, token_count
            x = inputs[0].detach()  # (1, seq, d)
            if fam == "gpt2":
                h = mlp.act(mlp.c_fc(x))
            elif fam == "gpt_neox":
                h = mlp.act(mlp.dense_h_to_4h(x))
            else:
                h = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
            vals = h.abs().sum(dim=(0, 1)).cpu().numpy()
            if act_sums is None:
                act_sums = vals
            else:
                act_sums += vals
            token_count += int(h.shape[1])

        handle = mlp.register_forward_hook(hook_fn)
        try:
            with self._no_backprop_guard():
                for text in neutral_texts:
                    enc = self.tokenizer(text, return_tensors="pt").to(self.device)
                    _ = self.model(**enc)
                    self.stats.forward_passes += 1
        finally:
            handle.remove()

        mean_abs_act = act_sums / max(1, token_count)
        if fam == "gpt2":
            out_norms = mlp.c_proj.weight.detach().norm(dim=1).cpu().numpy()
        elif fam == "gpt_neox":
            out_norms = mlp.dense_4h_to_h.weight.detach().norm(dim=0).cpu().numpy()
        else:
            out_norms = mlp.down_proj.weight.detach().norm(dim=0).cpu().numpy()

        impact = mean_abs_act * out_norms
        quiet_indices = np.argsort(impact)[:k]
        return quiet_indices, impact[quiet_indices]

    # ------------------------------------------------------------------
    # Primitive 2: Unified Model-Agnostic Atomic MLP KV Patchers
    # ------------------------------------------------------------------
    def apply_mlp_kv_patch(
        self,
        layer: int,
        unit_indices: Sequence[int],
        keys: np.ndarray,    # (k, d)
        biases: np.ndarray,  # (k,)
        values: np.ndarray,  # (k, d)
        description: str = "MLP KV patch",
    ) -> EditRecord:
        """
        Directly write k key-value rules into selected MLP neurons for GPT-2 or GPT-NeoX (Pythia).
        Zero extra modules, zero runtime overhead, zero gradients.
        """
        fam = self.arch_family
        mlp = self.get_mlp_module(layer)
        weights_touched = 0

        with self._no_backprop_guard():
            for i, j in enumerate(unit_indices):
                j = int(j)
                if fam == "gpt2":
                    k_t = torch.tensor(keys[i], dtype=mlp.c_fc.weight.dtype, device=self.device)
                    b_t = torch.tensor(biases[i], dtype=mlp.c_fc.bias.dtype, device=self.device)
                    v_t = torch.tensor(values[i], dtype=mlp.c_proj.weight.dtype, device=self.device)
                    mlp.c_fc.weight[:, j].copy_(k_t)
                    mlp.c_fc.bias[j].copy_(b_t)
                    mlp.c_proj.weight[j, :].copy_(v_t)
                    weights_touched += k_t.numel() + 1 + v_t.numel()
                elif fam == "gpt_neox":
                    k_t = torch.tensor(keys[i], dtype=mlp.dense_h_to_4h.weight.dtype, device=self.device)
                    b_t = torch.tensor(biases[i], dtype=mlp.dense_h_to_4h.bias.dtype, device=self.device)
                    v_t = torch.tensor(values[i], dtype=mlp.dense_4h_to_h.weight.dtype, device=self.device)
                    # nn.Linear weights are (out_features, in_features)
                    mlp.dense_h_to_4h.weight[j, :].copy_(k_t)
                    mlp.dense_h_to_4h.bias[j].copy_(b_t)
                    mlp.dense_4h_to_h.weight[:, j].copy_(v_t)
                    weights_touched += k_t.numel() + 1 + v_t.numel()
                else:
                    raise NotImplementedError(f"Use apply_swiglu_kv_patch for arch={fam}")

        if fam == "gpt2":
            pnames = [
                f"transformer.h.{layer}.mlp.c_fc.weight",
                f"transformer.h.{layer}.mlp.c_fc.bias",
                f"transformer.h.{layer}.mlp.c_proj.weight",
            ]
        else:
            pnames = [
                f"gpt_neox.layers.{layer}.mlp.dense_h_to_4h.weight",
                f"gpt_neox.layers.{layer}.mlp.dense_h_to_4h.bias",
                f"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.weight",
            ]

        rec = EditRecord(
            description=description,
            layer=layer,
            param_names=pnames,
            weights_touched=weights_touched,
        )
        self.stats.edits.append(rec)
        return rec

    def apply_swiglu_kv_patch(
        self,
        layer: int,
        unit_indices: Sequence[int],
        gates: np.ndarray,   # (k, d) -> gate_proj.weight[j, :]
        ups: np.ndarray,     # (k, d) -> up_proj.weight[j, :]
        downs: np.ndarray,   # (k, d) -> down_proj.weight[:, j]
        description: str = "SwiGLU bias-free KV patch",
    ) -> EditRecord:
        """
        Directly write k bias-free multiplicative key-value rules into selected
        Llama / SmolLM2 / Qwen2.5 / Gemma SwiGLU MLP neurons:
            gate_proj.weight[j, :] = gates[i]
            up_proj.weight[j, :]   = ups[i]
            down_proj.weight[:, j] = downs[i]
        Zero biases needed, zero extra modules, zero runtime overhead, zero gradients.
        """
        assert self.arch_family == "llama", f"apply_swiglu_kv_patch expects SwiGLU arch, got {self.arch_family}"
        mlp = self.get_mlp_module(layer)
        weights_touched = 0

        with self._no_backprop_guard():
            for i, j in enumerate(unit_indices):
                j = int(j)
                g_t = torch.tensor(gates[i], dtype=mlp.gate_proj.weight.dtype, device=self.device)
                u_t = torch.tensor(ups[i], dtype=mlp.up_proj.weight.dtype, device=self.device)
                d_t = torch.tensor(downs[i], dtype=mlp.down_proj.weight.dtype, device=self.device)
                mlp.gate_proj.weight[j, :].copy_(g_t)
                mlp.up_proj.weight[j, :].copy_(u_t)
                mlp.down_proj.weight[:, j].copy_(d_t)
                weights_touched += g_t.numel() + u_t.numel() + d_t.numel()

        rec = EditRecord(
            description=description,
            layer=layer,
            param_names=[
                f"model.layers.{layer}.mlp.gate_proj.weight",
                f"model.layers.{layer}.mlp.up_proj.weight",
                f"model.layers.{layer}.mlp.down_proj.weight",
            ],
            weights_touched=weights_touched,
        )
        self.stats.edits.append(rec)
        return rec

    def apply_gpt2_mlp_kv_patch(self, *args, **kwargs) -> EditRecord:
        return self.apply_mlp_kv_patch(*args, **kwargs)

    # ------------------------------------------------------------------
    # Evaluation helpers (strictly forward-only)
    # ------------------------------------------------------------------
    def next_token_logits(self, prompt: str) -> torch.Tensor:
        with self._no_backprop_guard():
            enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[0, -1, :].detach().cpu()
            self.stats.forward_passes += 1
            return logits

    def generate_greedy(self, prompt: str, max_new_tokens: int = 16) -> str:
        with self._no_backprop_guard():
            enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            self.stats.forward_passes += max_new_tokens
            gen_ids = out[0, enc["input_ids"].shape[1]:]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    def compute_perplexity(self, texts: Sequence[str]) -> float:
        """Compute average token perplexity on held-out neutral English texts."""
        total_nll = 0.0
        total_tokens = 0
        with self._no_backprop_guard():
            for text in texts:
                enc = self.tokenizer(text, return_tensors="pt").to(self.device)
                input_ids = enc["input_ids"]
                if input_ids.shape[1] < 2:
                    continue
                outputs = self.model(input_ids=input_ids, labels=input_ids)
                n_tok = int(input_ids.shape[1] - 1)
                total_nll += float(outputs.loss.item()) * n_tok
                total_tokens += n_tok
                self.stats.forward_passes += 1
        return float(np.exp(total_nll / max(1, total_tokens)))
