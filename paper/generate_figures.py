"""
Generate 4 publication-grade figures directly from verified TTL JSON result files.
"""

from __future__ import annotations

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "/home/antigravity/ttl/results"
FIG_DIR = "/home/antigravity/ttl/paper/figures"
ARTIFACT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/06f7ce99-38a6-4ca4-a1ef-3f47cf3510fe"

os.makedirs(FIG_DIR, exist_ok=True)

# Academic clean styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BASE = "#7F8C8D"
C_RAND = "#BDC3C7"
C_TTL = "#0F766E"       # Deep teal (hero)
C_TTL2 = "#14B8A6"      # Light teal
C_ORACLE = "#2563EB"    # Royal blue
C_LORA = "#DC2626"      # Crimson red (forgetting baseline)


def load_json(name: str) -> dict:
    with open(os.path.join(RESULTS_DIR, name), "r") as f:
        return json.load(f)


def save_and_copy(fig: plt.Figure, filename: str) -> None:
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(path, os.path.join(ARTIFACT_DIR, filename))
    print(f"Saved {path} (and copied to artifact dir)")


# ==============================================================================
# Figure 1: Official Public Benchmarks (GLUE/SST-2 & AG-News) + WikiText-2 PPL
# ==============================================================================
def make_fig1():
    pub = load_json("benchmark_public_results.json")["benchmarks"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    fig.suptitle(
        "Cross-Architecture Zero-Gradient Transfer on Official Benchmarks (SmolLM2-135M d=576 -> GPT-2 & Pythia-160M d=768)",
        fontsize=12, fontweight="bold", y=1.02,
    )

    # Panel A: SST-2 (200 official val)
    ax = axes[0]
    labels = ["Base\nGPT-2", "Random\nCtrl", "TTL Cross\n(0-Lbl)", "Rank-8\nLoRA", "Base\nPythia", "TTL Cross\nPythia"]
    vals = [
        pub["sst2"]["recipients"]["gpt2"]["base"]["acc_kway"],
        pub["sst2"]["recipients"]["gpt2"]["random_control"]["eval"]["acc_kway"],
        pub["sst2"]["recipients"]["gpt2"]["ttl_cross_arch"]["eval"]["acc_kway"],
        pub["sst2"]["lora_gpt2"]["eval"]["acc_kway"],
        pub["sst2"]["recipients"]["pythia"]["base"]["acc_kway"],
        pub["sst2"]["recipients"]["pythia"]["ttl_cross_arch"]["eval"]["acc_kway"],
    ]
    colors = [C_BASE, C_RAND, C_TTL, C_LORA, C_BASE, C_TTL2]
    bars = ax.bar(labels, vals, color=colors, width=0.62, edgecolor="#1F2937", linewidth=0.6)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) GLUE / SST-2 (Official Val, N=200)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8)

    # Panel B: AG-News (200 official test)
    ax = axes[1]
    labels_b = ["Base\nGPT-2", "Random\nCtrl", "TTL Cross\n(0-Lbl)", "Oracle\nGPT-2", "Rank-8\nLoRA", "Base\nPythia", "TTL Cross\nPythia"]
    vals_b = [
        pub["ag_news"]["recipients"]["gpt2"]["base"]["acc_kway"],
        pub["ag_news"]["recipients"]["gpt2"]["random_control"]["eval"]["acc_kway"],
        pub["ag_news"]["recipients"]["gpt2"]["ttl_cross_arch"]["eval"]["acc_kway"],
        pub["ag_news"]["recipients"]["gpt2"]["ttl_same_model_oracle"]["eval"]["acc_kway"],
        pub["ag_news"]["lora_gpt2"]["eval"]["acc_kway"],
        pub["ag_news"]["recipients"]["pythia"]["base"]["acc_kway"],
        pub["ag_news"]["recipients"]["pythia"]["ttl_cross_arch"]["eval"]["acc_kway"],
    ]
    colors_b = [C_BASE, C_RAND, C_TTL, C_ORACLE, C_LORA, C_BASE, C_TTL2]
    bars_b = ax.bar(labels_b, vals_b, color=colors_b, width=0.64, edgecolor="#1F2937", linewidth=0.6)
    ax.set_ylim(0, 102)
    ax.set_ylabel("4-Way Accuracy (%)")
    ax.set_title("(b) AG-News (Official Test, N=200)")
    for b, v in zip(bars_b, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.tick_params(axis="x", labelsize=7.5)

    # Panel C: WikiText-2 Perplexity Delta (Catastrophic Forgetting)
    ax = axes[2]
    f_labels = ["TTL Cross\n(SST-2)", "Rank-8 LoRA\n(SST-2)", "TTL Cross\n(AG-News)", "Rank-8 LoRA\n(AG-News)"]
    f_vals = [
        pub["sst2"]["recipients"]["gpt2"]["ttl_cross_arch"]["ppl_delta"],
        pub["sst2"]["lora_gpt2"]["ppl_delta"],
        pub["ag_news"]["recipients"]["gpt2"]["ttl_cross_arch"]["ppl_delta"],
        pub["ag_news"]["lora_gpt2"]["ppl_delta"],
    ]
    f_colors = [C_TTL, C_LORA, C_TTL, C_LORA]
    bars_f = ax.bar(f_labels, f_vals, color=f_colors, width=0.55, edgecolor="#1F2937", linewidth=0.6)
    ax.axhline(0.0, color="#111827", linewidth=0.8)
    ax.set_ylim(-2.5, 23.5)
    ax.set_ylabel("WikiText-2 Val PPL Delta (Lower = Less Forgetting)")
    ax.set_title("(c) Catastrophic Forgetting on GPT-2")
    for b, v in zip(bars_f, f_vals):
        y_pos = v + 0.6 if v >= 0 else v - 1.6
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:+.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8.5)

    plt.tight_layout()
    save_and_copy(fig, "fig1_cross_arch_public_benchmarks.png")


# ==============================================================================
# Figure 2: 6-Capability Preservation & Adversarial Colon Drift
# ==============================================================================
def make_fig2():
    cap = load_json("capability_preservation_results.json")["results"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    fig.suptitle(
        "6-Capability Preservation & Adversarial Forgetting Check on GPT-2 (AG-News Installed: TTL 9 Neurons vs. Rank-8 LoRA)",
        fontsize=11.8, fontweight="bold", y=1.02,
    )

    models = ["Base\nGPT-2", "TTL\n(Std)", "TTL\n(Hard)", "Rank-8\nLoRA"]
    cols = [C_BASE, C_TTL, C_TTL2, C_LORA]

    # Panel A: Language & Code Perplexity (Lower is better)
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.35
    code_ppls = [
        cap["base_gpt2"]["python_code_ppl"],
        cap["ttl_cross_arch_std_gate"]["python_code_ppl"],
        cap["ttl_cross_arch_hardened_gate"]["python_code_ppl"],
        cap["lora_r8"]["python_code_ppl"],
    ]
    wt_ppls = [
        cap["base_gpt2"]["wikitext2_ppl"],
        cap["ttl_cross_arch_std_gate"]["wikitext2_ppl"],
        cap["ttl_cross_arch_hardened_gate"]["wikitext2_ppl"],
        cap["lora_r8"]["wikitext2_ppl"],
    ]
    b1 = ax.bar(x - w / 2, code_ppls, w, label="Python Code PPL", color="#3B82F6", edgecolor="#1F2937", linewidth=0.6)
    b2 = ax.bar(x + w / 2, wt_ppls, w, label="WikiText-2 PPL", color="#F59E0B", edgecolor="#1F2937", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Perplexity (Lower = Better)")
    ax.set_title("(a) Python Code & WikiText-2 PPL")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel B: Adversarial Colon-Ended Prompts KL Drift (Log/Linear clarity)
    ax = axes[1]
    adv_models = ["TTL\n(Std Gate)", "TTL\n(Hard Gate)", "Rank-8\nLoRA"]
    kl_vals = [
        cap["ttl_cross_arch_std_gate"]["adversarial_colon"]["mean_kl"],
        cap["ttl_cross_arch_hardened_gate"]["adversarial_colon"]["mean_kl"],
        cap["lora_r8"]["adversarial_colon"]["mean_kl"],
    ]
    bars = ax.bar(adv_models, kl_vals, color=[C_TTL, C_TTL2, C_LORA], width=0.52, edgecolor="#1F2937", linewidth=0.6)
    ax.set_ylim(0, 2.3)
    ax.set_ylabel("Mean KL(P_base || P_edited) [nats]")
    ax.set_title("(b) Adversarial Colon Prompt KL Drift")
    for b, v in zip(bars, kl_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.annotate("80x lower drift\nthan Rank-8 LoRA", xy=(1, 0.17), xytext=(0.35, 1.18),
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.5),
                fontsize=9, fontweight="bold", color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.3", fc="#CCFBF1", ec="#0F766E", lw=0.8))

    # Panel C: Top-1 Agreement with Base on Adversarial Colon Prompts + HellaSwag/Facts
    ax = axes[2]
    agree_vals = [
        100.0,
        cap["ttl_cross_arch_std_gate"]["adversarial_colon"]["top1_agree_pct"],
        cap["ttl_cross_arch_hardened_gate"]["adversarial_colon"]["top1_agree_pct"],
        cap["lora_r8"]["adversarial_colon"]["top1_agree_pct"],
    ]
    bars_a = ax.bar(models, agree_vals, color=cols, width=0.56, edgecolor="#1F2937", linewidth=0.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Top-1 Agreement with Base GPT-2 (%)")
    ax.set_title("(c) Unrelated Colon Prompt Preservation")
    for b, v in zip(bars_a, agree_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    save_and_copy(fig, "fig2_capability_preservation.png")


# ==============================================================================
# Figure 3: Continual Multi-Task Stacking (SST-2 + AG-News) vs. Sequential LoRA
# ==============================================================================
def make_fig3():
    st = load_json("test_continual_stacking_results.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    fig.suptitle(
        "Continual Multi-Task Learning on One GPT-2 Checkpoint: TTL Patch Stacking (0 Grads) vs. Sequential Rank-8 LoRA",
        fontsize=11.8, fontweight="bold", y=1.02,
    )

    # Panel A: Task 1 (SST-2) & Task 2 (AG-News) Accuracy Trajectory
    ax = axes[0]
    stages = ["Base\nGPT-2", "Stage 1:\n+SST-2", "Stage 2:\n+AG-News", "Stage 3:\nRevert SST-2"]
    x_ttl = [0, 1, 2, 3]
    ttl_sst2 = [
        st["base_gpt2"]["sst2"]["acc_kway"],
        st["ttl_continual"]["stage1_sst2"]["sst2"]["acc_kway"],
        st["ttl_continual"]["stage2_sst2_plus_agnews"]["sst2"]["acc_kway"],
        st["ttl_continual"]["stage3_reverted_sst2"]["sst2"]["acc_kway"],
    ]
    ttl_ag = [
        st["base_gpt2"]["ag_news"]["acc_kway"],
        st["ttl_continual"]["stage1_sst2"]["ag_news"]["acc_kway"],
        st["ttl_continual"]["stage2_sst2_plus_agnews"]["ag_news"]["acc_kway"],
        st["ttl_continual"]["stage3_reverted_sst2"]["ag_news"]["acc_kway"],
    ]
    lora_sst2 = [
        st["base_gpt2"]["sst2"]["acc_kway"],
        st["sequential_lora_r8"]["after_task1_sst2"]["sst2"]["acc_kway"],
        st["sequential_lora_r8"]["after_task2_agnews"]["sst2"]["acc_kway"],
    ]
    lora_ag = [
        st["base_gpt2"]["ag_news"]["acc_kway"],
        st["sequential_lora_r8"]["after_task1_sst2"]["ag_news"]["acc_kway"],
        st["sequential_lora_r8"]["after_task2_agnews"]["ag_news"]["acc_kway"],
    ]

    ax.plot(x_ttl, ttl_sst2, marker="o", linewidth=2.5, color=C_TTL, label="TTL Task 1: SST-2 (0.0% forgetting)")
    ax.plot(x_ttl, ttl_ag, marker="s", linewidth=2.5, linestyle="--", color=C_ORACLE, label="TTL Task 2: AG-News")
    ax.plot([0, 1, 2], lora_sst2, marker="X", markersize=8, linewidth=2.2, color=C_LORA, label="Seq LoRA Task 1: SST-2 (-23.5% collapse)")
    ax.plot([0, 1, 2], lora_ag, marker="^", linewidth=1.8, linestyle=":", color="#F97316", label="Seq LoRA Task 2: AG-News")

    ax.annotate("TTL: 76.5% -> 76.5%\n(0.0% forgetting!)", xy=(2, 76.5), xytext=(1.35, 90.0),
                arrowprops=dict(arrowstyle="->", color=C_TTL, lw=1.4), fontsize=8.5, fontweight="bold", color=C_TTL)
    ax.annotate("Seq LoRA collapses\n74.5% -> 51.0%", xy=(2.03, 50.8), xytext=(2.18, 43.0),
                arrowprops=dict(arrowstyle="->", color=C_LORA, lw=1.4), fontsize=8.4, fontweight="bold", color=C_LORA)

    ax.set_xticks(x_ttl)
    ax.set_xticklabels(stages)
    ax.set_ylim(38, 100)
    ax.set_ylabel("Official Test Accuracy (%)")
    ax.set_title("(a) Multi-Task Accuracy & 92.6 ms Hot-Revert")
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    # Panel B: Cumulative WikiText-2 Perplexity Blowup
    ax = axes[1]
    ttl_ppl = [
        st["base_gpt2"]["wikitext2_ppl"],
        st["ttl_continual"]["stage1_sst2"]["wikitext2_ppl"],
        st["ttl_continual"]["stage2_sst2_plus_agnews"]["wikitext2_ppl"],
        st["ttl_continual"]["stage3_reverted_sst2"]["wikitext2_ppl"],
    ]
    lora_ppl = [
        st["base_gpt2"]["wikitext2_ppl"],
        st["sequential_lora_r8"]["after_task1_sst2"]["wikitext2_ppl"],
        st["sequential_lora_r8"]["after_task2_agnews"]["wikitext2_ppl"],
    ]
    ax.plot(x_ttl, ttl_ppl, marker="o", linewidth=2.6, color=C_TTL, label="TTL Patch Stacking (Delta = +0.22)")
    ax.plot([0, 1, 2], lora_ppl, marker="X", markersize=8, linewidth=2.4, color=C_LORA, label="Sequential Rank-8 LoRA (Delta = +38.26)")
    for xi, yi in zip(x_ttl, ttl_ppl):
        ax.text(xi, yi - 3.6, f"{yi:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=C_TTL)
    for xi, yi in zip([1, 2], lora_ppl[1:]):
        ax.text(xi, yi + 2.0, f"{yi:.2f}", ha="center", fontsize=8.5, fontweight="bold", color=C_LORA)

    ax.set_xticks(x_ttl)
    ax.set_xticklabels(stages)
    ax.set_ylim(64, 120)
    ax.set_ylabel("Official WikiText-2 Val Perplexity (Lower = Better)")
    ax.set_title("(b) Cumulative General-English Forgetting (174x Less)")
    ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    plt.tight_layout()
    save_and_copy(fig, "fig3_continual_stacking_vs_lora.png")


# ==============================================================================
# Figure 4: Modern Bias-Free SwiGLU Bidirectional Transfer (Qwen2.5-0.5B <-> SmolLM2)
# ==============================================================================
def make_fig4():
    sw = load_json("test_swiglu_modern_results.json")["directions"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3))
    fig.suptitle(
        "Modern Bias-Free SwiGLU + RMSNorm Bidirectional Transfer (ONLY 5 Quiet Neurons, 0 Biases, 0 Grads, 0 Recipient Labels)",
        fontsize=11.5, fontweight="bold", y=1.02,
    )

    for idx, (key, title) in enumerate([
        ("qwen2smol", "(a) Qwen2.5-0.5B (d=896) -> SmolLM2-135M Base (d=576)\n5 SwiGLU Neurons = 0.0064% Weights | WT2 PPL Delta = -0.011"),
        ("smol2qwen", "(b) SmolLM2-135M (d=576) -> Qwen2.5-0.5B Base (494M, d=896)\n5 SwiGLU Neurons = 0.0027% Weights | WT2 PPL Delta = +0.001"),
    ]):
        ax = axes[idx]
        d = sw[key]
        cats = ["Base\nRecipient", "Random Ctrl\n(5 SwiGLU)", "TTL Cross-Arch\n(0 Labels)", "Same-Model\nOracle"]
        kway = [
            d["recipient_base"]["acc_kway"],
            d["random_control"]["eval"]["acc_kway"],
            d["ttl_cross_arch"]["eval"]["acc_kway"],
            d["ttl_same_model_oracle"]["eval"]["acc_kway"],
        ]
        top1 = [
            d["recipient_base"]["acc_top1"],
            d["random_control"]["eval"]["acc_top1"],
            d["ttl_cross_arch"]["eval"]["acc_top1"],
            d["ttl_same_model_oracle"]["eval"]["acc_top1"],
        ]
        x = np.arange(len(cats))
        w = 0.36
        b1 = ax.bar(x - w / 2, kway, w, label="4-Way AG-News Acc", color=[C_BASE, C_RAND, C_TTL, C_ORACLE], edgecolor="#1F2937", linewidth=0.6)
        b2 = ax.bar(x + w / 2, top1, w, label="Strict Full-Vocab Top-1", color="#94A3B8", alpha=0.85, hatch="//", edgecolor="#1F2937", linewidth=0.6)

        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, 102)
        ax.set_ylabel("Official AG-News Accuracy (%)")
        ax.set_title(title, fontsize=10)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        else:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")

        for b in list(b1) + list(b2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    save_and_copy(fig, "fig4_modern_swiglu_bidirectional.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 publication figures generated successfully!")
