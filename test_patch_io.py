"""Fast offline check (tiny random models): an exported .ttlpatch.npz loads back bit-exactly.  Run: python test_patch_io.py"""

import os
import tempfile

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

import agent
from sandbox import SandboxStats, TTLSandbox
from test_continual_stacking import load_and_apply_ttl_patch, save_ttl_patch

D, UNITS = 16, [1, 5, 7]


def tiny_sandbox(kind: str) -> TTLSandbox:
    if kind == "gelu":
        model = GPT2LMHeadModel(GPT2Config(n_embd=D, n_layer=2, n_head=2, vocab_size=50))
    else:
        model = LlamaForCausalLM(LlamaConfig(hidden_size=D, intermediate_size=32, num_hidden_layers=2,
                                             num_attention_heads=2, num_key_value_heads=2, vocab_size=50))
    sb = TTLSandbox.__new__(TTLSandbox)
    sb.model, sb.device, sb.model_name, sb._snapshots = model, "cpu", kind, {}
    sb.stats = SandboxStats(total_params=sum(p.numel() for p in model.parameters()))
    return sb


def check_written(sb: TTLSandbox, kind: str, a, b, c) -> None:
    mlp = sb.get_mlp_module(1)
    if kind == "gelu":
        got = (mlp.c_fc.weight[:, UNITS].T, mlp.c_fc.bias[UNITS], mlp.c_proj.weight[UNITS])
    else:
        got = (mlp.gate_proj.weight[UNITS], mlp.up_proj.weight[UNITS], mlp.down_proj.weight[:, UNITS].T)
    for g, want in zip(got, (a, b, c)):
        assert torch.equal(g, torch.tensor(want)), kind


def main() -> None:
    rng = np.random.default_rng(0)
    rows = lambda: rng.standard_normal((len(UNITS), D)).astype(np.float32)
    bias = rng.standard_normal(len(UNITS)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        tk = agent.TTLAgentToolkit.__new__(agent.TTLAgentToolkit)
        tk.donor_name, tk.recipient_name, tk.task_name, tk._selected_donor_layer = "donor", "recipient", "task", 0
        agent.__file__ = os.path.join(tmp, "agent.py")  # export under the temp dir, not results/
        for kind, names in (("gelu", ("keys", "biases", "values")), ("swiglu", ("gates", "ups", "downs"))):
            tensors = (rows(), bias if kind == "gelu" else rows(), rows())
            tk._last_patch_tensors = {"type": kind, "layer": 1, "units": UNITS, **dict(zip(names, tensors))}
            path = tk.tool_export_patch(f"{kind}.ttlpatch.npz")["saved_path"]
            assert path.startswith(tmp)
            sb = tiny_sandbox(kind)
            assert load_and_apply_ttl_patch(sb, path)["units"] == UNITS
            check_written(sb, kind, *tensors)

        tensors = (rows(), bias, rows())
        path = os.path.join(tmp, "p", "s.ttlpatch.npz")
        save_ttl_patch(path, 1, UNITS, *tensors, {"task": "t"})
        sb = tiny_sandbox("gelu")
        load_and_apply_ttl_patch(sb, path)
        check_written(sb, "gelu", *tensors)
    print("patch export/load round trip: OK")


if __name__ == "__main__":
    main()
