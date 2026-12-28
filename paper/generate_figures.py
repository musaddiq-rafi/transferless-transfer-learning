"""
Draw every figure in the paper. Result figures read their numbers from results/*.json.

Figures are drawn at print size (text width 6.6 in) and saved twice: PDF for LaTeX, PNG for Markdown and the video.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
WIDTH = 6.6

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})

# One colour per method in every figure.
BASE, RANDOM, TTL, TTL_ALT, ORACLE, LORA = "#767676", "#CFCECE", "#0F4D92", "#7FA6D6", "#8BCF8B", "#B64342"
INK = "#272727"
EDGE = {"edgecolor": INK, "linewidth": 0.6}


def load_json(name: str) -> dict:
    with open(os.path.join(RESULTS_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {name}")


def ci95(acc: float, n: int) -> float:
    """Half-width of the normal-approximation 95% interval for an accuracy in percent."""
    p = acc / 100
    return 196 * np.sqrt(p * (1 - p) / n)


def label_bars(ax, bars, fmt="{:.1f}", offsets=None, size=6.8):
    pad = 0.015 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i, b in enumerate(bars):
        h = b.get_height()
        y = max(h, 0) + (offsets[i] if offsets else 0) + pad
        ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(h), ha="center", va="bottom", fontsize=size)


def box(ax, x, y, w, h, text, fc="white", ec=INK, size=7.5, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, **kw)


def arrow(ax, a, b, color=INK):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))


def fig_overview():
    fig = plt.figure(figsize=(WIDTH, 2.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    donor, recip = "#F6CFCB", "#DCE8F6"
    for x, title in [(0.0, "1  Align"), (3.75, "2  Pull back"), (6.85, "3  Select quiet units"), (10.15, "4  Write weights")]:
        ax.text(x, 4.05, title, fontsize=8.5, fontweight="bold", va="center")
    for x in (3.5, 6.6, 9.9):
        ax.plot([x, x], [0.1, 4.2], color=RANDOM, lw=0.8)

    box(ax, 0.0, 1.35, 0.95, 1.2, "Unlabeled\nprose and\ntask\nprompts", size=6.5)
    box(ax, 1.3, 2.5, 0.95, 0.8, "Donor $A$", fc=donor, size=7)
    box(ax, 1.3, 0.6, 0.95, 0.8, "Recip. $B$", fc=recip, size=7)
    box(ax, 2.6, 1.6, 0.7, 0.7, r"$\mathbf{M}$", size=10)
    arrow(ax, (0.95, 2.1), (1.3, 2.75)); arrow(ax, (0.95, 1.8), (1.3, 1.15))
    arrow(ax, (2.25, 2.75), (2.65, 2.32)); arrow(ax, (2.25, 1.15), (2.65, 1.58))
    ax.text(1.75, 0.2, r"ridge map, $d_B \times d_A$", ha="center", fontsize=7)

    box(ax, 3.75, 2.5, 1.15, 0.8, r"$\mathbf{W}_A$", fc=donor, size=9)
    box(ax, 5.2, 0.6, 1.15, 0.8, r"$\mathbf{W}_B$", fc=recip, size=9)
    arrow(ax, (4.5, 2.48), (5.55, 1.43))
    ax.text(5.2, 2.05, r"$\times\,\mathbf{M}$", fontsize=8.5)
    ax.text(5.0, 2.9, "probe trained on\ndonor labels", fontsize=6.6, va="center")
    ax.text(5.05, 0.2, r"$\mathbf{W}_B = \mathbf{M}\,\mathbf{W}_A$", ha="center", fontsize=7.5)

    impact = [1.5, 0.12, 1.1, 1.75, 0.08, 0.95, 1.35, 0.1, 1.2]
    for i, h in enumerate(impact):
        ax.bar(7.1 + 0.29 * i, h, 0.2, bottom=1.1, color=TTL if h < 0.2 else RANDOM)
    ax.plot([6.9, 9.65], [1.1, 1.1], color=INK, lw=0.8)
    ax.text(8.27, 3.2, "output on neutral prose", ha="center", fontsize=6.8)
    ax.text(8.27, 0.75, "last-layer MLP units of $B$", ha="center", fontsize=6.8)
    ax.text(8.27, 0.2, "keep the 5–9 quietest", ha="center", fontsize=7, color=TTL)

    box(ax, 10.15, 1.6, 1.0, 0.8, "Patched\n$B$", fc=recip, size=7)
    box(ax, 11.6, 2.45, 1.6, 0.85, "Other text:\ngate closed,\nunits silent", size=6.3)
    box(ax, 11.6, 0.65, 1.6, 0.85, "Task prompt:\ngate open,\nclass scored", size=6.3, ec=TTL)
    arrow(ax, (11.15, 2.15), (11.6, 2.75)); arrow(ax, (11.15, 1.85), (11.6, 1.2), TTL)
    ax.text(11.65, 0.2, "ordinary forward pass, no hooks", ha="center", fontsize=6.8)
    save_fig(fig, "fig0_ttl_overview")


def fig_mechanism():
    """The three curves are the actual unit equations, evaluated at the gate values used in the paper."""
    from math import erf
    gelu = np.vectorize(lambda z: z * 0.5 * (1 + erf(z / np.sqrt(2))))
    silu = lambda z: z / (1 + np.exp(-z))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.95))

    ax, z = axes[0], np.linspace(-12, 5, 400)
    ax.axvspan(-12, -5.5, color="#EEEEEE", lw=0)
    ax.plot(z, gelu(z), color=TTL, label="GELU")
    ax.plot(z, silu(z), color=LORA, ls="--", label="SiLU")
    ax.text(-8.75, 2.2, "neutral text:\nunit silent", ha="center", fontsize=7)
    ax.set(xlabel="Gate score $z$", ylabel="Activation", title="(a) Context gate", ylim=(-0.6, 5), xlim=(-12, 5))
    ax.legend(loc="upper left", handlelength=1.6)

    s = np.linspace(-3, 3, 200)
    for ax, title, closed, opened, ylab in [
        (axes[1], "(b) GELU pair", gelu(-5.5 + s) - gelu(-5.5 - s), gelu(5 + s) - gelu(5 - s), "Pair output"),
        (axes[2], "(c) SwiGLU unit", silu(-9.5) * s, silu(5) * s / silu(5), "Unit output (rescaled)"),
    ]:
        ax.axhline(0, color=RANDOM, lw=0.6); ax.axvline(0, color=RANDOM, lw=0.6)
        ax.plot(s, opened, color=TTL, label="gate open")
        ax.plot(s, closed, color=BASE, ls="--", label="gate closed")
        ax.set(xlabel="Class score $S_c$", ylabel=ylab, title=title, xticks=[-3, 0, 3])
        ax.legend(loc="upper left", handlelength=1.6)
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig0_quiet_neuron_mechanism")


def fig_public():
    pub = load_json("benchmark_public_results.json")["benchmarks"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw={"width_ratios": [1.25, 1.25, 0.8]}, layout="constrained")
    methods = [("Base", BASE), ("Random control", RANDOM), ("TTL", TTL), ("Same-model oracle", ORACLE), ("LoRA (GPT-2 only)", LORA)]
    for ax, task, title in [(axes[0], "sst2", "(a) SST-2"), (axes[1], "ag_news", "(b) AG-News")]:
        ax.set_ylim(0, 108)
        for g, key in enumerate(("gpt2", "pythia")):
            r = pub[task]["recipients"][key]
            vals = [r["base"]["acc_kway"]] + [r[k]["eval"]["acc_kway"] for k in ("random_control", "ttl_cross_arch", "ttl_same_model_oracle")]
            if key == "gpt2":
                vals.append(pub[task]["lora_gpt2"]["eval"]["acc_kway"])
            xs = np.arange(len(vals)) + g * 5.8
            err = [ci95(v, 200) for v in vals]
            bars = ax.bar(xs, vals, 0.86, color=[c for _, c in methods[:len(vals)]], yerr=err, error_kw={"lw": 0.7, "capsize": 1.5}, **EDGE)
            label_bars(ax, bars, offsets=err, size=5.8)
        chance = 50 if task == "sst2" else 25
        ax.axhline(chance, color=INK, lw=0.7, ls=":")
        ax.set_xticks([2, 7.3], ["GPT-2", "Pythia-160M"])
        ax.tick_params(axis="x", length=0)
        ax.set_title(title)
    axes[0].set_ylabel("Accuracy (%)")

    ax = axes[2]
    ax.set_ylim(-1.5, 23)
    for off, color, get in [(-0.2, TTL, lambda t: pub[t]["recipients"]["gpt2"]["ttl_cross_arch"]["ppl_delta"]),
                            (0.2, LORA, lambda t: pub[t]["lora_gpt2"]["ppl_delta"])]:
        bars = ax.bar(np.arange(2) + off, [get("sst2"), get("ag_news")], 0.38, color=color, **EDGE)
        label_bars(ax, bars, "{:+.1f}")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks([0, 1], ["SST-2", "AG-News"])
    ax.set_ylabel("WikiText-2 perplexity change")
    ax.set_title("(c) Side effect on GPT-2")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, **EDGE) for _, c in methods], [m for m, _ in methods],
               loc="outside lower center", ncol=5, handlelength=1.1, columnspacing=1.4)
    save_fig(fig, "fig1_cross_arch_public_benchmarks")


def fig_robustness():
    rows = [("Base", "base", BASE), ("Base, label bias removed", "base_prior_corrected", BASE), ("Random control", "random_control", "#A0A0A0"),
            ("TTL", "ttl_published", TTL), ("TTL, disjoint prompts", "ttl_disjoint", TTL), ("TTL, prose only", "ttl_prose_only", TTL_ALT),
            ("Same-model oracle", "same_model_oracle", "#4E9A4E")]
    res = {k: load_json(f"robustness_{k}_results.json")["tasks"] for k in ("gpt2", "pythia")}
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.1), sharey=True)
    for ax, (key, task, title) in zip(axes, [("gpt2", "sst2", "SST-2, GPT-2"), ("pythia", "sst2", "SST-2, Pythia"),
                                             ("gpt2", "ag_news", "AG-News, GPT-2"), ("pythia", "ag_news", "AG-News, Pythia")]):
        r = res[key][task]
        for i, (_, name, color) in enumerate(rows):
            draws = [d["large"] for d in r["per_draw"][name]]
            ax.plot(draws, np.full(len(draws), i), "o", ms=3, color=color, alpha=0.45, mew=0)
            ax.plot(np.mean(draws), i, "|", ms=10, mew=1.8, color=color)
        ax.axvline(50 if task == "sst2" else 25, color=INK, lw=0.7, ls=":")
        ax.set_title(title)
        ax.set_xlim((33, 85) if task == "sst2" else (10, 92))
        ax.grid(axis="x", color="#E6E6E6", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.supxlabel("Accuracy (%)", fontsize=8)
    fig.tight_layout(w_pad=0.6, pad=0.3)
    save_fig(fig, "fig5_robustness")


def fig_preservation():
    cap = load_json("capability_preservation_results.json")["results"]
    keys = ["base_gpt2", "ttl_cross_arch_std_gate", "ttl_cross_arch_hardened_gate", "lora_r8"]
    names, colors = ["Base", "TTL\n(std.)", "TTL\n(hard.)", "LoRA"], [BASE, TTL, TTL_ALT, LORA]
    adv = lambda m: [cap[k]["adversarial_colon"][m] for k in keys[1:]]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.9))
    for ax, vals, title, ylab, top, fmt in [
        (axes[0], [cap[k]["python_code_ppl"] for k in keys], "(a) Python code", "Perplexity", 40, "{:.1f}"),
        (axes[1], [cap[k]["wikitext2_ppl"] for k in keys], "(b) WikiText-2", "Perplexity", 112, "{:.1f}"),
        (axes[2], adv("mean_kl"), "(c) Drift on\ncolon prompts", "Mean KL (nats)", 2.4, "{:.2f}"),
        (axes[3], adv("top1_agree_pct"), "(d) Agreement on\ncolon prompts", "Same top-1 token (%)", 118, "{:.0f}"),
    ]:
        k = 4 - len(vals)
        ax.set_ylim(0, top)
        label_bars(ax, ax.bar(names[k:], vals, 0.7, color=colors[k:], **EDGE), fmt)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", length=0, labelsize=6.8)
    fig.tight_layout(w_pad=0.8, pad=0.3)
    save_fig(fig, "fig2_capability_preservation")


def fig_stacking():
    st = load_json("test_continual_stacking_results.json")
    ttl = [st["base_gpt2"]] + [st["ttl_continual"][k] for k in ("stage1_sst2", "stage2_sst2_plus_agnews", "stage3_reverted_sst2")]
    lora = [st["base_gpt2"]] + [st["sequential_lora_r8"][k] for k in ("after_task1_sst2", "after_task2_agnews")]
    stages = ["Base", "+ SST-2", "+ AG-News", "− SST-2"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.95))
    for ax, get, title, ylab, ylim in [
        (axes[0], lambda s: s["sst2"]["acc_kway"], "(a) SST-2 (first task)", "Accuracy (%)", (38, 90)),
        (axes[1], lambda s: s["ag_news"]["acc_kway"], "(b) AG-News (second task)", "Accuracy (%)", (38, 90)),
        (axes[2], lambda s: s["wikitext2_ppl"], "(c) WikiText-2", "Perplexity", (65, 115)),
    ]:
        for runs, color, marker, ls, name in [(ttl, TTL, "o", "-", "TTL"), (lora, LORA, "s", "--", "Sequential LoRA")]:
            ax.plot(range(len(runs)), [get(s) for s in runs], ls, marker=marker, ms=4, lw=1.4, color=color, label=name)
        ax.set_xticks(range(4), stages, rotation=25, ha="right", rotation_mode="anchor")
        ax.set(title=title, ylabel=ylab, ylim=ylim, xlim=(-0.25, 3.25))
        ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    axes[0].legend(loc="lower left", handlelength=2)
    fig.tight_layout(w_pad=1.0, pad=0.3)
    save_fig(fig, "fig3_continual_stacking_vs_lora")


def fig_swiglu():
    sw = load_json("test_swiglu_modern_results.json")["directions"]
    names, colors = ["Base", "Random\ncontrol", "TTL", "Same-model\noracle"], [BASE, RANDOM, TTL, ORACLE]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True)
    for ax, key, n, title in [(axes[0], "qwen2smol", 200, "(a) Qwen2.5-0.5B → SmolLM2-135M"), (axes[1], "smol2qwen", 120, "(b) SmolLM2-135M → Qwen2.5-0.5B")]:
        d = sw[key]
        evals = [d["recipient_base"]] + [d[k]["eval"] for k in ("random_control", "ttl_cross_arch", "ttl_same_model_oracle")]
        ax.set_ylim(0, 105)
        for off, metric, hatch in [(-0.2, "acc_kway", None), (0.2, "acc_top1", "////")]:
            vals = [e[metric] for e in evals]
            err = [ci95(v, n) for v in vals]
            bars = ax.bar(np.arange(4) + off, vals, 0.38, color=colors if hatch is None else "white", hatch=hatch,
                          yerr=err, error_kw={"lw": 0.7, "capsize": 1.5}, **EDGE)
            label_bars(ax, bars, offsets=err, size=6.5)
        ax.set_xticks(range(4), names)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title)
    axes[0].set_ylabel("AG-News accuracy (%)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=BASE, **EDGE), plt.Rectangle((0, 0), 1, 1, fc="white", hatch="////", **EDGE)],
               ["4-way (best of the class tokens)", "Top-1 over the full vocabulary"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout(w_pad=1.0, pad=0.3)
    save_fig(fig, "fig4_modern_swiglu_bidirectional")


if __name__ == "__main__":
    for draw in (fig_overview, fig_mechanism, fig_public, fig_preservation, fig_stacking, fig_swiglu, fig_robustness):
        draw()
