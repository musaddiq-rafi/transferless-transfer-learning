# Transferless Transfer Learning (TTL)

> **Zero-gradient, cross-architecture weight-space compilation and capability transplanting for LLMs.**

📄 **Compiled PDF:** [`paper/TTL_Paper.pdf`](paper/TTL_Paper.pdf) · **Markdown:** [`paper/paper.md`](paper/paper.md) · **arXiv LaTeX:** [`paper/main.tex`](paper/main.tex) · **Figures:** [`paper/figures/`](paper/figures/)

TTL tests whether we can break two core assumptions of modern machine learning:
1. Adapting a pretrained model's weights requires **gradient descent** (backpropagation / SFT / LoRA).
2. Transferring weights or learned capabilities between two LLMs requires **identical architectures and hidden dimensions**.

All TTL experiments run inside a strictly gradient-free sandbox ([`sandbox.py`](sandbox.py)) that freezes all parameters (`requires_grad=False`) and overrides `torch.Tensor.backward()`.

---

## Core Mechanism

1. **Unsupervised Cross-Architecture Alignment (`fit_cross_arch_translator`):** Using only unlabeled texts (prose plus task-formatted prompts) and forward passes, compute a closed-form regularized linear translator $M \in \mathbb{R}^{d_B \times d_A}$ mapping between incompatible LLM hidden spaces (e.g., Llama $d=576$ ↔ GPT-2 / GPT-NeoX $d=768$), choosing regularization via unsupervised 5-fold CV $R^2$. The GPT-2 and Pythia benchmarks use a fixed donor layer (27).
2. **Pullback Subspace Transfer (0 Labels on Recipient):** Extract a $K$-class readout subspace $W_A \in \mathbb{R}^{d_A \times K}$ inside Donor Model A only, and translate it via pullback $W_B = M W_A \in \mathbb{R}^{d_B \times K}$ into Recipient Model B — without ever showing Recipient B a single task label.
3. **$(2K+1)$-Neuron Differential Key-Value Circuit:** Select the $2K+1$ quietest MLP neurons on neutral English text in Recipient B's final layer and fold a context-gated differential circuit directly into the raw MLP weights:
   - On neutral English: context gate $C(x) \le -5.5 \implies \text{GELU}(z) \approx 0$ (**near-zero catastrophic forgetting**).
   - On task prompts: $\text{GELU}(C + S_c) - \text{GELU}(C - S_c) \approx 2 S_c(x)$, canceling $C(x)$ identically and steering logits cleanly along LayerNorm-aware unembedding directions.

---

## Verified Experimental Results

Full logs and raw JSON outputs live in [`results/`](results/).

### Smoke Test A — Zero-Gradient Task Edit vs. AdamW (`GPT-2`, 60 Unseen Reviews)
| Method | Unseen Binary | Unseen Top-1 (50k) | Unseen Paraphrase | Neutral PPL (Δ) | Backprop | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 56.7% | 0.0% | 81.7% | 31.79 *(+0.00)* | 0 | 0.0000% |
| **TTL (Ours, 0-Grad, 3 neurons)** | **93.3%** | **65.0%** | **88.3%** | **31.78 *(−0.01)*** | **0** | **0.00371%** |
| AdamW Fine-Tune (Layer 11 MLP) | 81.7% | 81.7% | 75.0% | 43.37 *(+11.58)* | 256 | 3.795% |

The AdamW baseline is unseeded and varies between runs: two later runs gave 90.0% (ΔPPL +6.79) and 91.7% (ΔPPL +5.70). The TTL row was identical in all runs.

### Smoke Test B — Cross-Architecture Multi-Skill Transplant (`SmolLM2-135M` $d=576$ → `GPT-2` $d=768$)
Both **Sentiment** (60 unseen reviews) and **Science vs. Sports** (40 unseen headlines) installed simultaneously into **6 quiet MLP neurons (`0.00741%`)** with **0 gradients** and **0 labels on `GPT-2`**:

| Method | Sent Bin | Sent Top-1 | Topic Bin | Topic Top-1 | Neutral PPL (Δ) | GPT-2 Labels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 56.7% | 0.0% | 100.0% | 0.0% | 31.79 *(+0.00)* | 0 |
| Random-Direction Control (6n) | 75.0% | 35.0% | 65.0% | 47.5% | 31.81 *(+0.02)* | 0 |
| **TTL Cross-Arch (Generic Anchors Only)** | **85.0%** | **40.0%** | **100.0%** | **80.0%** | **31.79 *(−0.00)*** | **0** |
| **TTL Cross-Arch (Generic + Unlabeled)** | **95.0%** | **48.3%** | **100.0%** | **77.5%** | **31.79 *(−0.00)*** | **0** |
| TTL Same-Model Oracle (`GPT-2`) | 93.3% | 45.0% | 100.0% | 77.5% | 31.79 *(−0.00)* | 32+24 |

### Smoke Test C — 4-Class Subspace Transplant Across 3 LLM Families vs. LoRA
**Donor:** `HuggingFaceTB/SmolLM2-135M-Instruct` (Llama, 30L, $d=576$) → **Recipients:** `openai-community/gpt2` (GPT-2, 12L, $d=768$) and `EleutherAI/pythia-160m` (GPT-NeoX, 12L, $d=768$). Evaluated on **80 unseen 4-class headlines** (*World / Sports / Business / Science*):

| Method | 4-Way Acc | Top-1 (50k) | Neutral PPL (Δ) | Rec Labels | Backprop | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 92.5% | 0.0% | 31.79 *(+0.00)* | 0 | 0 | 0.00000% |
| `GPT-2` Random 4-Class Control (9n) | 27.5% | 25.0% | 31.84 *(+0.05)* | 0 | 0 | 0.01112% |
| **`GPT-2` TTL Cross-Arch (`SmolLM2 → GPT-2`)** | **100.0%** | **100.0%** | **31.84 *(+0.05)*** | **0** | **0** | **0.01112%** |
| `GPT-2` LoRA ($r=8$, L10–11) | 100.0% | 100.0% | 34.22 *(+2.43)* | 48 | 480 | 0.09860% |
| Base `Pythia-160M` (GPT-NeoX) | 70.0% | 0.0% | 34.49 *(+0.00)* | 0 | 0 | 0.00000% |
| `Pythia-160M` Random 4-Class Control (9n) | 56.2% | 56.2% | 34.51 *(+0.03)* | 0 | 0 | 0.00852% |
| **`Pythia-160M` TTL Cross-Arch (`SmolLM2 → Pythia`)** | **100.0%** | **100.0%** | **34.51 *(+0.03)*** | **0** | **0** | **0.00852%** |

*Honest boundary (Part C3):* Pushing a single 1D `SmolLM2-Instruct − Base` vector into `GPT-2` Layer 11 did not fix `GPT-2`'s mid-layer factual Q&A copying loops (`EM 5% → 5%`), confirming that generative loop repair requires multi-layer / attention-circuit edits.

### Official Public Benchmarks — `GLUE/SST-2` (200 Val) + `AG-News` (200 Test) + `WikiText-2` Val PPL
Donor: `SmolLM2-135M-Instruct` ($d=576$) → Recipients: `GPT-2` ($d=768$) and `Pythia-160M` ($d=768$). **0 gradients, 0 labels ever shown to either recipient.**

| Benchmark & Method | K-Way Acc | Top-1 (50k) | WikiText-2 PPL (Δ) | Rec Labels | Backprop | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SST-2** · Base `GPT-2` | 59.0% | 0.0% | 72.59 *(+0.00)* | 0 | 0 | 0.00000% |
| **SST-2** · `GPT-2` Random Control (5n) | 46.0% | 46.0% | 73.04 *(+0.45)* | 0 | 0 | 0.00618% |
| **SST-2** · **`GPT-2` TTL Cross-Arch (`SmolLM2 → GPT-2`)** | **76.5%** | **76.5%** | **72.99 *(+0.40)*** | **0** | **0** | **0.00618%** |
| **SST-2** · `GPT-2` Rank-8 LoRA (L10–11, AdamW) | 74.5% | 74.5% | 91.23 *(+18.63)* | 64 | 512 | 0.09860% |
| **SST-2** · Base `Pythia-160M` | 53.0% | 0.0% | 69.56 *(+0.00)* | 0 | 0 | 0.00000% |
| **SST-2** · `Pythia-160M` Random Control (5n) | 57.0% | 57.0% | 74.03 *(+4.47)* | 0 | 0 | 0.00473% |
| **SST-2** · **`Pythia-160M` TTL Cross-Arch (`SmolLM2 → Pythia`)** | **71.5%** | **71.5%** | **71.12 *(+1.56)*** | **0** | **0** | **0.00473%** |
| **SST-2** · `Pythia-160M` Same-Model Oracle (0-Grad) | 73.0% | 73.0% | 71.56 *(+2.00)* | 64 | 0 | 0.00473% |
| **AG-News** · Base `GPT-2` | 64.0% | 0.0% | 72.59 *(+0.00)* | 0 | 0 | 0.00000% |
| **AG-News** · `GPT-2` Random Control (9n) | 21.5% | 20.0% | 72.37 *(−0.22)* | 0 | 0 | 0.01112% |
| **AG-News** · **`GPT-2` TTL Cross-Arch (`SmolLM2 → GPT-2`)** | **84.0%** | **83.5%** | **72.37 *(−0.22)*** | **0** | **0** | **0.01112%** |
| **AG-News** · `GPT-2` Same-Model Oracle (0-Grad) | 80.5% | 80.0% | 72.37 *(−0.22)* | 80 | 0 | 0.01112% |
| **AG-News** · `GPT-2` Rank-8 LoRA (L10–11, AdamW) | 84.0% | 84.0% | 92.04 *(+19.45)* | 80 | 640 | 0.09860% |
| **AG-News** · Base `Pythia-160M` | 50.0% | 0.0% | 69.56 *(+0.00)* | 0 | 0 | 0.00000% |
| **AG-News** · `Pythia-160M` Random Control (9n) | 44.0% | 44.0% | 69.60 *(+0.04)* | 0 | 0 | 0.00852% |
| **AG-News** · **`Pythia-160M` TTL Cross-Arch (`SmolLM2 → Pythia`)** | **84.5%** | **84.5%** | **69.60 *(+0.04)*** | **0** | **0** | **0.00852%** |
| **AG-News** · `Pythia-160M` Same-Model Oracle (0-Grad) | 82.5% | 82.5% | 69.60 *(+0.04)* | 80 | 0 | 0.00852% |

### Robustness Check (8 calibration draws, larger test sets)
K-way accuracy (%, mean ± s.d.; SST-2 n=800, AG-News n=1000), from `robustness_check.py`. AG-News transfer holds up, including when alignment uses prompts the donor probe never saw. SST-2 transfer is weak: on Pythia it does not beat removing the label bias from the unedited model.

| Method | SST-2 · GPT-2 | SST-2 · Pythia-160M | AG-News · GPT-2 | AG-News · Pythia-160M |
| :--- | :---: | :---: | :---: | :---: |
| Base recipient | 59.9 | 52.9 | 67.6 | 53.6 |
| Base, label bias removed (no edit) | 70.1 ± 1.7 | 69.6 ± 1.1 | 69.4 ± 0.6 | 60.3 ± 0.3 |
| Random-direction control | 45.3 ± 5.5 | 52.3 ± 4.4 | 26.5 ± 7.6 | 24.4 ± 8.0 |
| TTL (as published) | 75.6 ± 3.7 | 69.2 ± 4.4 | 85.5 ± 0.7 | 85.1 ± 0.8 |
| TTL, disjoint alignment prompts | 73.0 ± 4.5 | 67.5 ± 4.2 | 85.5 ± 0.7 | 85.4 ± 1.0 |
| TTL, prose-only alignment | 63.5 ± 4.1 | 59.5 ± 3.4 | 82.6 ± 1.1 | 82.3 ± 0.9 |
| Same-model oracle | 76.0 ± 1.7 | 68.1 ± 2.4 | 84.2 ± 1.8 | 82.3 ± 2.7 |
| Donor probe (inside donor) | 74.7 ± 3.8 | 74.7 ± 3.8 | 84.9 ± 1.0 | 84.9 ± 1.0 |

### 6-Capability Preservation & Adversarial Forgetting Check (`GPT-2`, AG-News Installed)
Does editing `GPT-2` weights hurt **unrelated skills** — Commonsense (`HellaSwag` 100), Factual Knowledge (25), Python Code (20 snippets with colons), WikiText-2, or **Adversarial Colon-Ended Prompts** (`\nAnswer:`, `\nFrench:`, `\nSummary:`, `def ...:`)?

| Model | Target `AG-News` | `HellaSwag` (100) | Facts (25) | Python Code PPL | WikiText-2 PPL | Adv-Colon KL | Adv-Colon Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` (Untouched) | 64.0% *(Top-1: 0%)* | 21.0% | 32.0% | 24.32 | 72.59 | 0.0000 | 100.0% |
| **TTL Cross-Arch (Std Gate, 0-Grad)** | **84.0%** *(83.5%)* | **22.0%** | **36.0%** | **23.86** | **72.37** | **0.0258** | **95.0%** |
| **TTL Cross-Arch (Hard Gate, 0-Grad)** | **83.5%** *(82.0%)* | **22.0%** | **36.0%** | **23.86** | **72.37** | **0.0244** | **95.0%** *(5% false trig)* |
| Rank-8 LoRA (640 grads, 80 labels) | 84.0% *(84.0%)* | 20.0% | 36.0% | **32.25 *(+33% worse)*** | **92.04 *(+27% worse)*** | **1.9515 *(80× worse)*** | **40.0%** |

### Test D — 8-Draw Modern Bias-Free SwiGLU + RMSNorm Bidirectional Transfer (`Qwen2.5-0.5B` ↔ `SmolLM2-135M`)
Proves native weight editing on modern **bias-free SwiGLU + RMSNorm + GQA** architectures across **4 total LLM families** (`GPT-2`, `GPT-NeoX/Pythia`, `Llama/SmolLM2`, `Qwen2.5`) across **8 calibration draws** (`robustness_swiglu.py`, `results/robustness_swiglu_results.json`), with zero-label donor layer selection (`Score(l) = DonorCV * TaskSubspaceCos`, auto-selecting `L21` on Qwen2.5 and `L28` on SmolLM2) and distractor-suppressed Top-1 calibration. Exploiting SwiGLU's native multiplicative gate $\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$ cuts neuron count in half (**only $K+1 = 5$ quiet units**, zero bias parameters, zero gradients, zero recipient labels):

| Direction & Method (Official `AG-News`, 8 Draws + `WikiText-2` Val PPL) | K-Way Acc | Top-1 | WikiText-2 PPL (Δ) | Rec Labels | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SmolLM2-135M-Instruct` ($d=576$, `L28`) → `Qwen2.5-0.5B` Base (494M, $d=896$, `n=400`, 5 units)** | | | | | |
| Base `Qwen2.5-0.5B` (vocab 151,936) | 59.2% | 0.0% | 29.96 *(+0.00)* | 0 | 0.00000% |
| Base, label bias removed (no edit) | 70.2 ± 1.0% | 0.0% | 29.96 *(+0.00)* | 0 | 0.00000% |
| Random 4-Class Control (5 bias-free SwiGLU units) | 27.9 ± 5.4% | 27.4 ± 5.7% | 29.96 *(−0.001)* | 0 | 0.00272% |
| **TTL Cross-Arch (`SmolLM2 → Qwen2.5`, 5 units)** | **84.4 ± 1.6%** | **83.9 ± 1.4%** | **29.96 *(−0.0014)*** | **0** | **0.00272%** |
| TTL, disjoint alignment prompts | 83.5 ± 1.2% | 83.1 ± 1.1% | 29.96 *(−0.0014)* | 0 | 0.00272% |
| Same-Model Oracle (`Qwen2.5-0.5B`, 5 units) | 81.4 ± 2.8% | 80.9 ± 2.6% | 29.96 *(−0.0014)* | 80 | 0.00272% |
| Donor Probe (`SmolLM2` `L28`) | 83.2 ± 1.6% | — | — | — | — |
| **`Qwen2.5-0.5B` ($d=896$, `L21`) → `SmolLM2-135M` Base ($d=576$, `n=600`, 5 units)** | | | | | |
| Base `SmolLM2-135M` | 63.0% | 0.0% | 39.43 *(+0.00)* | 0 | 0.00000% |
| Base, label bias removed (no edit) | 64.4 ± 0.7% | 0.0% | 39.43 *(+0.00)* | 0 | 0.00000% |
| Random 4-Class Control (5 bias-free SwiGLU units) | 29.1 ± 8.6% | 25.3 ± 11.4% | 39.42 *(−0.011)* | 0 | 0.00642% |
| **TTL Cross-Arch (`Qwen2.5 → SmolLM2`, orig. K-way scaling)** | **84.7 ± 1.2%** | 45.7 ± 3.8% | **39.42 *(−0.0111)*** | **0** | **0.00642%** |
| **TTL Cross-Arch (`Qwen2.5 → SmolLM2`, distractor-suppressed Top-1)** | 78.7 ± 3.6% | **71.9 ± 17.0%** | **39.42 *(−0.0113)*** | **0** | **0.00642%** |
| Donor Probe (`Qwen2.5` `L21`) | 82.4 ± 2.7% | — | — | — | — |

### Fair Tuned & Neutral-KL LoRA Pareto Sweep + Runtime Activation-Hook Fidelity (`tuned_lora_and_hooks.py`)
1. **Weight-Folding Fidelity (8 Draws, `n=800` SST-2 / `n=1,000` AG-News):** Permanent weight-folded TTL matches online runtime activation-hook steering within **−0.55 to +0.16 pp** in K-way accuracy across all four settings tested; the Top-1 gap reaches −1.84 pp on `GPT-2` AG-News (`GPT-2` AG-News: Hook `86.1±0.5%` vs. TTL `85.5±0.7%`; `Pythia-160M` AG-News: Hook `85.3±0.8%` vs. TTL `85.1±0.8%`; `GPT-2` SST-2: Hook `75.5±3.6%` vs. TTL `75.6±3.7%`; `Pythia-160M` SST-2: Hook `69.3±3.9%` vs. TTL `69.2±4.4%`), requiring zero runtime hooks or inference wrappers.
2. **Tuned & Neutral-KL-Regularized LoRA Pareto (`GPT-2`, 3 Draws, same 16 WikiText-2 neutral passages as TTL):**
   - **AG-News (`n=1,000`):** Best Neutral-KL LoRA (`lr=3e-4`, 8 ep, $\lambda=2.0$) reaches `85.5 ± 0.8%`, `ΔPPL = +0.49`, `AdvKL = 0.086`, `Agree = 78.3%` vs. TTL **`85.5 ± 0.7%`**, **`ΔPPL = −0.22`**, **`AdvKL = 0.022`** (more than `3×` lower), **`Agree = 96.3%`** (TTL: 8-draw means).
   - **SST-2 (`n=800`):** Best Neutral-KL LoRA reaches `74.0 ± 4.1%`, `ΔPPL = +1.21`, `AdvKL = 0.330`, `Agree = 76.7%` vs. TTL (std gate, 8 draws) `75.6 ± 3.7%`, `ΔPPL = +0.23`, `AdvKL = 0.670` (0.04 to 1.44 across draws), `Agree = 83.8%`. The hardened gate, which uses 10 extra unlabeled colon prompts that LoRA did not receive, gives `75.7 ± 3.7%`, `ΔPPL = −0.20`, `AdvKL = 0.011`, `Agree = 100.0%` over the same 8 draws (`hardened_gate_check.py`).

### Multi-Template Paraphrase-Robust Gate (`test_paraphrase_gate.py`)
Training the context gate on 6 prompt templates (4 colon + 2 non-colon) and evaluating on 6 disjoint held-out unseen paraphrases (`1,200` evaluations/task):
- **AG-News:** Unseen-paraphrase strict Top-1 more than doubles (`17.7% → 40.2%`; K-way `59.7% → 74.9%`) at `ΔPPL = −0.22`, `AdvKL = 0.159`, `90%` agreement.
- **SST-2:** Unseen non-colon Top-1 doubles (`31.0% → 65.2%`), exposing an explicit **specificity–invariance trade-off** (`ΔPPL = +5.09`, `AdvKL = 1.64`) for single-hyperplane gates on prose-like phrases.

### Extended Multi-Class Benchmarks (`DBPedia-14`, `TREC-6`, `Emotion-6`), Anchor Curve & 4-Skill Stacking (`benchmark_extended_and_scaling.py`)
Donor: `SmolLM2-135M-Instruct` → `GPT-2` & `Pythia-160M` (5 draws; `DBPedia-14` `K=14`, `n=700`; `TREC-6` `K=6`, full `500` test; `Emotion-6` `K=6`, `n=360`):

| Task ($K$) & Recipient | Base | Prior-Removed | Random Ctrl | **TTL Cross-Arch** | Disjoint | Donor Probe | Oracle | ΔPPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DBPedia-14` ($K=14$, 29u) · `GPT-2`** | 59.6% | 68.6 ± 0.3% | 13.7 ± 2.9% | **85.9 ± 0.6%** | 83.8 ± 1.4% | 76.5 ± 2.2% | 86.8 ± 0.9% | +0.61 |
| **`DBPedia-14` ($K=14$, 29u) · `Pythia-160M`** | 55.1% | 68.2 ± 0.5% | 12.4 ± 4.5% | **81.7 ± 1.2%** | 79.8 ± 1.9% | 76.5 ± 2.2% | 83.9 ± 1.7% | +1.51 |
| **`TREC-6` ($K=6$, 13u) · `GPT-2`** | 17.6% | 26.2 ± 0.4% | 17.5 ± 3.9% | **50.7 ± 3.8%** | 48.3 ± 2.4% | 58.0 ± 3.9% | 49.0 ± 4.9% | −0.10 |
| **`TREC-6` ($K=6$, 13u) · `Pythia-160M`** | 23.6% | 29.6 ± 1.5% | 15.1 ± 2.1% | **52.4 ± 3.1%** | 49.3 ± 2.3% | 58.0 ± 3.9% | 51.2 ± 5.3% | +0.05 |
| **`Emotion-6` ($K=6$, 13u) · `GPT-2`** | 25.8% | 47.1 ± 1.2% | 19.0 ± 3.4% | 43.3 ± 4.4% | 39.7 ± 3.3% | 42.3 ± 3.9% | 45.8 ± 3.6% | +0.25 |
| **`Emotion-6` ($K=6$, 13u) · `Pythia-160M`** | 19.2% | 36.1 ± 0.8% | 18.6 ± 3.3% | 36.9 ± 3.0% | 34.5 ± 2.4% | 42.3 ± 3.9% | 37.2 ± 3.7% | +0.79 |

- **Empirical Transfer Law:** Semantic, topical, and question-type tasks (`AG-News`, `DBPedia-14`, `TREC-6`) beat label-bias removal and random controls across incompatible architectures (`+13.5` to `+24.5 pp` over label-bias removal, `+33.2` to `+72.2 pp` over random controls), whereas shallow affective tasks (`SST-2`, `Emotion-6`) are bounded by weak donor linear probes and recipient prior bias.
- **Label Leakage Check:** Aligning on prompts the donor probe never saw lowers `DBPedia-14` accuracy by about 2 pp and `TREC-6` by 2–3 pp (within the draw-to-draw spread for `TREC-6`).
- **4-Skill Simultaneous Stacking (`GPT-2`, 40 quiet units = `0.0494%` of weights):** Stacking `SST-2 + AG-News + TREC-6 + Emotion-6` simultaneously achieves `77.0% / 84.0% / 55.2% / 49.7%` with **≤ 0.2 pp max inter-task forgetting** (`ΔPPL = +0.58`), and selectively reverting `AG-News` and `TREC-6` leaves `SST-2` (`77.0%`) and `Emotion-6` (`50.0%`) completely intact (`ΔPPL = −0.15`). Each gate is fitted with the other tasks' unlabeled prompts as negatives.
- **Anchor Efficiency (`AG-News`, `GPT-2`):** Prose-only alignment scales from `55.5%` (`N=10` anchors) to `78.0%` (`N=200`); prose+task alignment saturates at `84.0%` from `N=0` generic anchors.

### Test E — Continual Multi-Task Stacking & Portable `.ttlpatch` Algebra vs. Sequential LoRA
Installing official **`GLUE/SST-2`** (20.9 KB patch, 5 neurons) and then official **`AG-News`** (47.9 KB patch, 9 disjoint neurons) sequentially into ONE `GPT-2` checkpoint (**0 gradients, 0 labels on `GPT-2`**) vs. **Sequential Rank-8 LoRA** (1,152 gradient steps, 144 labels):

| Stage | `SST-2` (Top-1) | `AG-News` (Top-1) | WikiText-2 PPL (Δ) | Task-1 Forgetting |
| :--- | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 59.0% *(0.0%)* | 64.0% *(0.0%)* | 72.59 *(+0.00)* | N/A |
| TTL Stage 1 (`SST-2` only, 20.9 KB, 5n) | 76.5% *(76.5%)* | 64.0% *(0.0%)* | 72.72 *(+0.13)* | N/A |
| **TTL Stage 2 (`SST-2` + `AG-News`, 14n = 0.017%)** | **76.5% *(76.5%)*** | **83.5% *(82.5%)*** | **72.81 *(+0.22)*** | **0.0% (Zero!)** |
| TTL Stage 3 (`git revert SST-2` in 92.6 ms) | 59.0% *(0.0%)* | 83.5% *(82.5%)* | 72.68 *(+0.09)* | *(reverted)* |
| Seq LoRA Stage 1 (`SST-2`, 512 grads) | 74.5% *(74.5%)* | 65.0% *(0.0%)* | 91.23 *(+18.63)* | N/A |
| Seq LoRA Stage 2 (`+AG-News`, 1,152 grads) | **51.0% *(51.0%)*** | 82.0% *(82.0%)* | **110.85 *(+38.26 — 174× worse)*** | **−23.5% (Collapsed!)** |

### Autonomous LLM Weight-Space Editor (`agent.py`)
Pluggable multi-provider tool-calling agent (`--provider gemini | openai | demo`) over the autograd-blocked TTL Sandbox. Verified end-to-end with the scripted `demo` policy, not a live LLM (`results/agent_demo_trace.json`): inspects models, picks Donor Layer 28 (`88.8%` donor CV), patches `GPT-2` (`57.5% → 80.0%`, Top-1 `0% → 80.0%`, PPL `−0.18`), catches `10.0%` adversarial colon false triggers, rolls back, hardens the context gate (`10.0% → 5.0%` false triggers with 0% accuracy loss), and exports a portable `47.9 KB` `.ttlpatch.npz`.

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# One-command reproduction of the primary SmolLM2 -> GPT-2 AG-News experiment (~2 min CPU):
python reproduce_main.py

# Isolated computational cost comparison (TTL vs. Tuned & Neutral-KL LoRA):
python benchmark_cost.py

# Full paper experiment suite:
python smoke_test_a.py                                # Zero-gradient task edit vs. AdamW on GPT-2
python smoke_test_b.py                                # Cross-architecture transplant: SmolLM2-135M -> GPT-2
python smoke_test_c.py                                # 4-class 3-family transplant + LoRA + Instruct-Base diff
python benchmark_public.py --task sst2                # Official GLUE/SST-2 + WikiText-2 benchmark
python benchmark_public.py --task ag_news             # Official AG-News + WikiText-2 benchmark
python robustness_check.py --recipient gpt2           # 8 calibration draws, leak-free alignment, label-bias baseline (also: pythia)
python tuned_lora_and_hooks.py                        # Tuned & Neutral-KL LoRA Pareto sweep + 8-draw runtime hook comparison
python hardened_gate_check.py                         # Standard vs. hardened gate on GPT-2 over all 8 draws
python test_paraphrase_gate.py                        # Multi-template paraphrase-robust gate on 6 unseen prompt phrasings
python robustness_swiglu.py                           # 8-draw bidirectional SwiGLU transfer + distractor-suppressed Top-1 + auto layer select
python benchmark_extended_and_scaling.py              # TREC-6, Emotion-6, DBPedia-14, anchor curve, and 4-skill stacking
python test_patch_io.py                               # Fast offline check: patch export/load round trip
python check_capabilities.py --mode ttl               # 6-capability preservation & adversarial forgetting suite
python test_swiglu_modern.py --dir qwen2smol          # Single-draw SwiGLU check: Qwen2.5-0.5B -> SmolLM2-135M
python test_continual_stacking.py                     # Continual multi-task stacking vs Sequential Rank-8 LoRA
python agent.py --provider demo --task ag_news        # Autonomous LLM Weight-Space Editor (supports gemini/openai/demo)
python paper/generate_figures.py                      # Regenerate all 10 vector PDF + 300-DPI PNG figures
python paper/build_markdown.py                        # Rebuild paper/paper.md from paper/main.tex
```

### Billion-Parameter GPU Scaling (`1.4B–7.6B`, Dual Tesla T4, `results/scale_1b_8b_results.json`)
Five cross-architecture pairs evaluated across **8 disjoint draws on `AG-News` (`n=1,000`)** and **5 disjoint draws on `DBPedia-14` (`n=700`)** + `WikiText-2` validation PPL, with zero gradients, zero recipient labels, and automatic zero-label donor layer selection:

| Pair (`Donor → Recipient`) | Task (`L`, Units, `% Weights`) | Base | Prior Rem. | Rand | **TTL (Top-1)** | Disjoint | Oracle | Donor | $\Delta$PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-1.7B` → `Qwen2.5-1.5B` | AG-News (`L23`, 5u, `0.0015%`) | 75.7 | 78.7 | 32.3 | **88.8 ± 0.6** (`88.1`) | 89.0 | 87.5 | 87.8 | `+0.007` |
| `SmolLM2-1.7B` → `Qwen2.5-1.5B` | DBPedia-14 (`L23`, 15u, `0.0045%`) | 79.9 | 80.8 | 18.9 | **92.9 ± 0.5** (`92.9`) | 92.1 | 93.1 | 90.5 | `+0.023` |
| `Qwen2.5-1.5B` → `SmolLM2-1.7B` | AG-News (`L25`, 5u, `0.0018%`) | 74.5 | 76.0 | 32.9 | **88.7 ± 0.8** (`88.3`) | 88.8 | 88.6 | 86.6 | `−0.002` |
| `Qwen2.5-1.5B` → `SmolLM2-1.7B` | DBPedia-14 (`L22`, 15u, `0.0054%`) | 75.3 | 76.5 | 14.7 | **89.6 ± 1.3** (`89.6`) | 90.0 | 90.3 | 93.2 | `+0.127` |
| `Qwen2.5-3B` → `SmolLM2-1.7B` | AG-News (`L35`, 5u, `0.0018%`) | 74.5 | 76.0 | 32.9 | **88.4 ± 1.0** (`88.1`) | 88.6 | 88.6 | 87.3 | `−0.002` |
| `Qwen2.5-3B` → `SmolLM2-1.7B` | DBPedia-14 (`L32`, 15u, `0.0054%`) | 75.3 | 76.5 | 14.7 | **89.7 ± 1.7** (`89.7`) | 90.0 | 90.3 | 95.3 | `+0.133` |
| `Qwen2.5-7B` → `SmolLM2-1.7B` | AG-News (`L27`, 5u, `0.0018%`) | 74.5 | 76.0 | 32.9 | **88.8 ± 0.7** (`88.5`) | 88.7 | 88.6 | 87.6 | `−0.001` |
| `Qwen2.5-7B` → `SmolLM2-1.7B` | DBPedia-14 (`L25`, 15u, `0.0054%`) | 75.3 | 76.5 | 14.7 | **89.4 ± 1.6** (`89.4`) | 89.6 | 90.3 | 94.9 | `+0.135` |
| `Qwen2.5-1.5B` → `Pythia-1.4B` | AG-News (`L22`, 9u, `0.0026%`) | 58.3 | 63.5 | 31.9 | **88.0 ± 1.4** (`70.9`) | 88.3 | 86.7 | 87.1 | `−0.002` |
| `Qwen2.5-1.5B` → `Pythia-1.4B` | DBPedia-14 (`L22`, 29u, `0.0084%`) | 69.4 | 73.8 | 13.2 | **92.5 ± 0.6** (`89.0`) | 92.0 | 92.5 | 93.2 | `+1.225` |

Reproducible GPU scripts: [`notebooks/ttl_scale_1b_8b_colab.ipynb`](notebooks/ttl_scale_1b_8b_colab.ipynb) and [`kaggle_gpu/ttl_scale_gpu.py`](kaggle_gpu/ttl_scale_gpu.py).

## Roadmap
- [x] Strictly gradient-free sandbox (`sandbox.py`) supporting **4 LLM families**: GPT-2, GPT-NeoX (Pythia), Llama (SmolLM2), and Qwen2.5 (bias-free SwiGLU)
- [x] Smoke Tests A, B, and C + Official public benchmarks (`SST-2`, `AG-News`, `TREC-6`, `Emotion-6`, `DBPedia-14`, `WikiText-2`)
- [x] Multi-draw robustness (8 draws on GPT-2, Pythia, Qwen2.5, SmolLM2; 5 draws on extended multi-class benchmarks) & zero-label donor layer selection
- [x] Fair Tuned & Neutral-KL LoRA Pareto sweep + Runtime activation-hook equivalence + Multi-template paraphrase gate
- [x] 6-Capability Preservation, 4-Skill Simultaneous Stacking (`≤0.2 pp` forgetting), & Portable `.ttlpatch.npz` Algebra
- [x] `1.4B–7.6B` GPU scaling suite (`SmolLM2-1.7B`, `Qwen2.5-1.5B/3B/7B`, `Pythia-1.4B`) on dual Tesla T4 GPUs
- [x] Camera-ready LaTeX paper (`paper/main.tex`, `paper/TTL_Paper.pdf`, 10 vector figures, zero em-dashes)

