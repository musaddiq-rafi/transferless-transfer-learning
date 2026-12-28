# Transferless Transfer Learning: Zero-Gradient Cross-Architecture Capability Transplanting via Quiet-Neuron Weight-Space Compilation

**Musaddiq Rafi**  
*Independent Research · December 2026*  
*Code & Artifacts:* `musaddiq-rafi/transferless-transfer-learning`

---

## Abstract

Two foundational assumptions govern modern deep learning adaptation: (1) modifying a pretrained neural network's weights to support a downstream task requires gradient descent over labeled target data, and (2) transferring learned parameters between two models requires identical architectures and hidden dimensions. Building on recent evidence of Weight-Space Programming, we introduce **Transferless Transfer Learning (TTL)** — a strictly gradient-free framework that compiles and transplants learned capabilities directly across **incompatible Large Language Model (LLM) architectures** with **zero backpropagation** and **zero task labels ever shown to the recipient model**.

Given an arbitrary Donor LLM $A$ (width $d_A$) and an incompatible Recipient LLM $B$ (width $d_B \neq d_A$, different layer count, normalization, activation, and tokenizer), TTL operates in four closed-form steps inside an autograd-blocked sandbox: (i) **unsupervised cross-architecture alignment** via regularized linear translation $M \in \mathbb{R}^{d_B \times d_A}$ over unlabeled prose anchors, (ii) **zero-label pullback transfer** $W_B = M W_A$ of a donor-extracted $K$-class subspace, (iii) **quiet-neuron isolation** selecting the lowest-impact MLP neurons on neutral text, and (iv) **architecture-native key-value compilation** — folding either a $(2K+1)$-neuron Differential GELU circuit (`GPT-2`, `GPT-NeoX`) or a bias-free $(K+1)$-neuron Multiplicative SwiGLU circuit (`Llama`, `Qwen2.5`) directly into raw weights with zero inference overhead.

Across **four distinct LLM families** (`SmolLM2-135M`, `GPT-2`, `Pythia-160M`, and `Qwen2.5-0.5B`) on official **`GLUE/SST-2`**, **`AG-News`**, and **`WikiText-2`** benchmarks, TTL matches or outperforms well-tuned Rank-8 LoRA while touching only **$0.0027\%$–$0.011\%$** of parameters:
- On official `GLUE/SST-2`, transplanting from `SmolLM2-135M` ($d=576$) into `GPT-2` ($d=768$) achieves **76.5%** accuracy (**+2.0 pts over Rank-8 LoRA** at 74.5%) with **47× less `WikiText-2` forgetting** ($\Delta\text{PPL} = +0.40$ vs. $+18.63$).
- On official `AG-News`, zero-label cross-architecture transplants achieve **84.0%** on `GPT-2` and **84.5%** on `Pythia-160M`, **surpassing both recipients' own supervised same-model oracles** (80.5% and 82.5%) with zero `WikiText-2` degradation ($\Delta\text{PPL} = -0.22$ and $+0.04$ vs. $+19.45$ for LoRA).
- On a **6-capability preservation audit** (`HellaSwag`, Factual Knowledge, Python Code, `WikiText-2`, and 20 adversarial colon-ended prompts), TTL preserves all unrelated skills with **80× lower adversarial KL drift** than LoRA ($0.0244$ vs. $1.9515$ nats; 95% vs. 40% Top-1 agreement).
- In **continual multi-task stacking** (`SST-2` followed by `AG-News` in one checkpoint), TTL suffers **0.0% inter-task forgetting** ($76.5\% \to 76.5\%$) and supports **92.6 ms** per-skill hot-reverts via portable $21$–$48\text{ KB}$ `.ttlpatch` files, whereas Sequential Rank-8 LoRA collapses on Task 1 ($74.5\% \to 51.0\%$, $-23.5\%$) and degrades `WikiText-2` by $+38.26$ PPL (**174× worse**).
- Extending natively to **modern bias-free SwiGLU + RMSNorm models** with only **$5$ quiet neurons** (zero bias parameters), bidirectional `Qwen2.5-0.5B` $\leftrightarrow$ `SmolLM2-135M` transfers reach **84.0%** ($\Delta\text{PPL}=-0.011$) and **77.5%** ($\Delta\text{PPL}=+0.001$).
- We also candidly report a **negative boundary result** (single-layer `Instruct - Base` pushforward fails to cure mid-layer generative copying loops) and release a pluggable **Autonomous LLM Weight-Space Editor (`agent.py`)** verified end-to-end with autonomous rollback and gate hardening.

---

## 1. Introduction

For the past decade, transfer learning in deep neural networks has been synonymous with gradient-based optimization: adapt a pretrained model via full fine-tuning, Low-Rank Adaptation (LoRA; Hu et al., 2022), or knowledge distillation by computing backward passes over labeled target data. Similarly, weight-space model merging techniques such as Task Arithmetic (Ilharco et al., 2023) and TIES-Merging (Yadav et al., 2023) require all participating checkpoints to share an identical architecture, layer count, and hidden coordinate basis.

Recently, Takehi et al. (Nov 2026) demonstrated *Sparks of Weight-Space Programming (WSP)*, showing that frontier language models can inspect neural weights directly, synthesize small control policies from scratch, and repair localized reasoning loops in `Qwen3.5-0.8B` by ablating $0.016\%$ of weights without gradient descent. However, a central open question remained: **can direct weight editing transfer genuinely useful multi-class capabilities across completely different pretrained LLM architectures — without gradient descent, without target labels on the recipient, and without catastrophic forgetting?**

Two structural obstacles prevent naive manual weight editing on pretrained networks:
1. **Arbitrary Coordinate Bases:** Stochastic gradient descent rotates internal representations into arbitrary, model-specific bases; neuron $j$ in a 30-layer Llama model ($d=576$) has no direct correspondence to neuron $j$ in a 12-layer GPT-2 ($d=768$) or 24-layer Qwen2.5 ($d=896$).
2. **Polysemantic Superposition & Normalization Coupling:** Overwriting active weights corrupts superposed unrelated skills, while LayerNorm and RMSNorm non-linearly rescale residual updates.

We resolve both obstacles with **Transferless Transfer Learning (TTL)**, turning weight-space editing into a deterministic, architecture-aware compilation pipeline operable either analytically or via any tool-calling frontier LLM.

```mermaid
flowchart LR
    A["Donor LLM A (e.g., Qwen2.5 d=896 or SmolLM2 d=576)"] -->|Unlabeled WikiText Anchors| M["Closed-Form Cross-Arch Translator M (d_B x d_A)"]
    B["Recipient LLM B (GPT-2 / Pythia / SmolLM2 / Qwen2.5)"] -->|Unlabeled WikiText Anchors| M
    A -->|Donor-Only Subspace W_A| P["Zero-Label Pullback W_B = M W_A"]
    M --> P
    P --> C["Architecture-Native Quiet-MLP Compiler (GELU 2K+1 or Bias-Free SwiGLU K+1)"]
    B -->|Lowest-Impact Quiet Units + Context Gate| C
    C -->|Direct Atomic Weight Fold, 0 Gradients| OUT["Patched Recipient B (~0.003%-0.011% Weights, ~0% Forgetting)"]
```

### Summary of Contributions
1. **Zero-Gradient Cross-Architecture Capability Transplanting:** We formulate unsupervised dual-ridge representation alignment paired with pullback subspace transfer ($W_B = M W_A$), enabling zero-label transfer across **4 incompatible LLM families** (`GPT-2`, `GPT-NeoX`, `Llama`, `Qwen2.5`).
2. **Architecture-Native Quiet-Neuron Circuits (GELU & Bias-Free SwiGLU):** We derive a $(2K+1)$-neuron Differential GELU circuit with exact common-mode cancellation and a novel **bias-free $(K+1)$-neuron SwiGLU circuit** that leverages multiplicative gating, an implicit-constant vector $u_{\text{task}}$, and closed-form RMSNorm inversion to halve neuron count with zero bias parameters.
3. **Comprehensive Forgetting & Continual Learning Audits:** On official `GLUE/SST-2`, `AG-News`, `WikiText-2`, `HellaSwag`, Python code, factual recall, and adversarial colon prompts, TTL achieves **47×–174× less general-language forgetting**, **80× lower adversarial KL drift**, and **0.0% continual inter-task forgetting** compared to Rank-8 LoRA.
4. **Portable Neural Patch Algebra & Autonomous LLM Editor:** Each skill compiles into a $21$–$48\text{ KB}$ `.ttlpatch.npz` file supporting millisecond hot-swapping and `git revert`-style removal, exposed via a pluggable multi-provider tool-calling harness (`agent.py`).
5. **Honest Mechanistic Boundary Mapping:** We explicitly document where single-layer weight compilation fails (curing mid-layer generative copying loops in `GPT-2` via 1D `Instruct - Base` pushforward), delineating readout/routing transfer from deep multi-layer circuit synthesis.

---

## 2. Related Work

**Weight-Space Programming (WSP).** Takehi et al. (Nov 2026) coined Weight-Space Programming to describe general-purpose LLMs reading, repairing, and writing neural network weights directly without training loops, repairing reasoning loops in `Qwen3.5-0.8B` while noting failure to add missing math skills to non-looping `Gemma 3 270M`. Concurrent Nov 2026 preprints explored compiling in-context learning task vectors into silent MLP units within a single model (*Weight-Space Programming Writes In-Context Learning*, `arXiv:2611.26841`) and installing synthetic skills (*WeightCode*, `arXiv:2611.25476`). TTL extends WSP from *intra-model* editing to **cross-architecture, zero-label capability transplanting** across 4 distinct transformer families, including bias-free SwiGLU models, with rigorous continual learning and 6-capability preservation audits.

**Mechanistic Interpretability & Model Editing.** Feed-forward MLP layers act as key-value memories (Geva et al., 2021), transformer circuits decompose cleanly into residual-stream read/write operations (Elhage et al., 2021), localized factual associations can be edited analytically via rank-one updates (ROME; Meng et al., 2022), and high-level behaviors such as refusal are often mediated by low-dimensional directions (Arditi et al., 2024). TTL synthesizes these insights into context-gated, differential/multiplicative quiet-neuron circuits engineered explicitly for zero-forgetting multi-class transfer.

**Cross-Model Alignment & Parameter-Efficient Adaptation.** The Platonic Representation Hypothesis (Huh et al., 2024) posits that sufficiently trained neural networks converge toward linearly alignable semantic manifolds. While LoRA (Hu et al., 2022) reduces trainable parameter counts, it still requires gradient descent, labeled target data, and suffers severe catastrophic forgetting during sequential continual learning. Model merging methods (Task Arithmetic, Ilharco et al., 2023; TIES-Merging, Yadav et al., 2023) remain restricted to identical architectures. TTL bridges both worlds: cross-architecture transfer without gradients and zero-overhead deployment directly inside raw checkpoint tensors.

---

## 3. Method: Transferless Transfer Learning (TTL)

### 3.1 Strictly Gradient-Free Sandbox
All TTL compilation runs inside [`TTLSandbox`](../sandbox.py), which enforces `requires_grad_(False)` across all parameters and monkey-patches `torch.Tensor.backward` to raise `GradientForbiddenError` during every inspection, alignment, and patching operation. Every edit is atomic, supports full checkpoint snapshots and rollback, and accounts for exact forward passes and modified parameter counts.

### 3.2 Unsupervised Cross-Architecture Alignment
Let $A$ be a Donor LLM with $L_A$ layers and hidden size $d_A$, and $B$ be an incompatible Recipient LLM with $L_B$ layers and hidden size $d_B$ (generally $d_A \neq d_B$, $L_A \neq L_B$, and distinct tokenizers). Given $N$ **unlabeled** anchor texts (generic `WikiText-2` prose plus unlabeled task prompt strings, with zero labels), we collect post-norm MLP input activations $H_A^{(\ell)} \in \mathbb{R}^{N \times d_A}$ at candidate late donor layers $\ell$ and $H_B \in \mathbb{R}^{N \times d_B}$ at recipient's final layer $L_B - 1$.

After centering and RMS-normalizing ($\tilde{H}_B, \tilde{H}_A$), we solve the closed-form dual ridge regression problem:
$$M_\lambda = \tilde{H}_B^\top \left( \tilde{H}_B \tilde{H}_B^\top + \lambda I_N \right)^{-1} \tilde{H}_A \in \mathbb{R}^{d_B \times d_A}$$
and rescale $M = (\sigma_A / \sigma_B) M_\lambda$ so that $(H_B - \mu_B) M \approx (H_A - \mu_A)$. Both the regularization $\lambda \in \{1, 5, 15, 50, 150, 500\}$ and the optimal geometric twin layer $\ell_A^*$ are selected strictly via **unsupervised 5-fold cross-validated $R^2$** on the unlabeled anchors (or joint alignment $\times$ donor-CV score inside the autonomous agent).

### 3.3 Zero-Label Pullback Subspace Transfer
Inside Donor $A$ **only**, we extract a $K$-class task readout subspace $W_A \in \mathbb{R}^{d_A \times K}$ via closed-form 5-fold CV multi-class dual ridge regression on Donor calibration activations (0 gradients). Recipient $B$ **never observes a single task label**. Instead, we transport the skill subspace across architectures via linear pullback:
$$W_B = \text{col-norm}\!\left( M W_A \right) \in \mathbb{R}^{d_B \times K}$$
Each class decision threshold $\tau_c = \text{mean}(X_{\text{task}, B} w_{B, c})$ and dispersion scale $s_c = \text{std}(X_{\text{task}, B} w_{B, c})$ are estimated purely from the **unlabeled** task prompt activations in $B$.

### 3.4 Quiet-Neuron Isolation
To guarantee minimal perturbation to pretrained representations, we pass neutral `WikiText-2` prose through Recipient $B$ and rank every MLP neuron $j \in \{1, \dots, d_{\text{ff}}\}$ in layer $L_B - 1$ by its neutral output impact:
$$\text{Impact}(j) = \mathbb{E}_{t \sim \text{neutral}}\!\left[|h_j(t)|\right] \cdot \| W_{\text{out}, j} \|_2$$
We allocate only the $m$ quietest neurons ($m = 2K+1$ for GELU; $m = K+1$ for SwiGLU) as isolated weight-space registers.

### 3.5 Architecture-Native Key-Value Compilation

#### Regime I: $(2K+1)$-Neuron Differential GELU Circuit (`GPT-2`, `GPT-NeoX`)
For biased GELU MLPs ($\text{MLP}(x) = W_{\text{out}}\,\text{GELU}(W_{\text{in}} x + b)$), we fit a closed-form ridge context gate $w_{\text{ctx}}$ separating unlabeled task prompts $X_{\text{task}}$ from neutral prose tokens $X_{\text{neu}}$, orthogonalize each class direction $w_{B, c} \perp w_{\text{ctx}}$, and scale $\beta_{\text{ctx}}$ until every neutral calibration token satisfies pre-activation $z \le -5.5$ (where $\text{GELU}(-5.5) \approx -10^{-7}$):
- **Mode neuron ($j_0$):** $z_0(x) = C(x) = \beta_{\text{ctx}}(w_{\text{ctx}}^\top x - \tau_{\text{ctx}})$, writing $v_{\text{mode}}$ (mean LayerNorm-aware unembedding of the $K$ class tokens minus constant unlabeled prior token bias).
- **Differential class pairs ($j_{c+}, j_{c-}$ for $c = 1 \dots K$):**
  $$z_{c\pm}(x) = C(x) \pm S_c(x), \qquad v_{c\pm} = \pm a_{\text{cls}} v_{\text{cls}, c}$$
On neutral text, $C(x) \le -5.5$ silences all $2K+1$ neurons identically. On task prompts ($C(x) \gg 2$), GELU behaves linearly, so the common-mode gate **cancels algebraically**:
$$\text{GELU}(C(x) + S_c(x)) - \text{GELU}(C(x) - S_c(x)) \approx 2 S_c(x)$$
driving clean, balanced logit updates along exact LayerNorm-aware unembedding directions $v_t \propto \text{zero-mean}(g \odot (W_{\text{lm}}[t] - \bar{W}_{\text{lm}}))$.

#### Regime II: Bias-Free $(K+1)$-Neuron Multiplicative SwiGLU Circuit (`Llama`, `SmolLM2`, `Qwen2.5`)
Modern LLMs omit MLP bias terms entirely and replace GELU + LayerNorm with SwiGLU + RMSNorm:
$$\text{MLP}(x) = W_{\text{down}}\Big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\Big)$$
We turn this apparent constraint into a **2× efficiency advantage**:
1. **Bias-Free Homogeneous Gate ($w_{\text{gate}}$):** Exploiting the anisotropic cone of post-RMSNorm activations, weighted un-centered ridge solves for a pure linear vector $w_{\text{gate}}$ (shifted via an implicit-constant vector $u_{\text{all}}$ satisfying $X_{\text{all}} u_{\text{all}} \approx \mathbf{1}$) such that $w_{\text{gate}}^\top x_{\text{task}} \gg 0$ and $w_{\text{gate}}^\top x_{\text{neu}} \le -9.5$ ($\text{SiLU}(-9.5) \approx -0.0007$).
2. **Bias-Free Implicit Constant ($u_{\text{task}}$):** Solving $(X_{\text{task}}^\top X_{\text{task}} + \lambda I) u_{\text{task}} = X_{\text{task}}^\top \mathbf{1}$ yields a virtually exact virtual bias across unseen task prompts (empirical $\text{std}(X_{\text{task}} u_{\text{task}}) = 0.0014$–$0.0024$).
3. **Single-Neuron Signed Class Readout ($K+1$ neurons total!):** Because SwiGLU multiplies $\text{SiLU}(W_{\text{gate}} x)$ by $W_{\text{up}} x$, a **single quiet neuron per class** implements gated signed readout natively:
   $$W_{\text{gate}}[j_c] = \beta_{\text{gate}} w_{\text{gate}}, \qquad W_{\text{up}}[j_c] = \frac{w_{B, c} - \tau_c u_{\text{task}}}{s_c \cdot \overline{\text{SiLU}(C)}}, \qquad W_{\text{down}}[:, j_c] = R_{\text{cls}}\, v_{\text{cls}, c}$$
4. **Exact Closed-Form RMSNorm Inversion:** Measuring the recipient's pre-RMSNorm residual RMS ($\text{rms}_h$) and unlabeled logit gap $G_{\text{gap}}$ to current Top-1, the required write norm $R$ accounting for RMSNorm denominator growth is solved analytically:
   $$R = \frac{a \cdot \text{rms}_h}{\sqrt{\max(0.25,\; 1 - a^2 / d_B)}}, \qquad a = \frac{\Delta_{\text{target}}}{\text{gain}}$$

### 3.6 Portable Patch Algebra & Autonomous LLM Editor
Each compiled edit is serialized into a compressed `.ttlpatch.npz` file ($21$–$48\text{ KB}$) storing only `(layer, unit_indices, keys/gates, biases/ups, values/downs, metadata)`. Multiple skills occupy disjoint quiet neurons with mutual-exclusion gates, enabling continual multi-task stacking and instant `git revert`-style removal. Our tool harness ([`agent.py`](../agent.py)) exposes 8 structured JSON tools (`inspect_models`, `probe_alignment`, `extract_donor_skill`, `locate_quiet_neurons`, `compile_and_patch`, `verify_checkpoint`, `rollback`, `export_patch`) to any provider (`gemini`, `openai`-compatible, or a 0-credit deterministic `demo` policy).

---

## 4. Experiments and Results

All experiments use deterministic seeds (`seed=42`), strictly disjoint train/validation/test splits from official HuggingFace datasets (`nyu-mll/glue` SST-2, `fancyzhx/ag_news`, `Salesforce/wikitext` `wikitext-2-raw-v1`, `Rowan/hellaswag`), and verify `.backward()` blocking on every model. Fair gradient baselines use well-tuned Rank-8 LoRA ($\alpha=16$) on Layers 10–11 MLPs trained with AdamW ($\text{lr}=3\times 10^{-4}$, cosine decay, gradient clipping $1.0$).

### 4.1 Official Public Benchmarks Across 3 LLM Families (`SST-2` & `AG-News`)

![Cross-Architecture Official Public Benchmarks](figures/fig1_cross_arch_public_benchmarks.png)
*Figure 1: Official `GLUE/SST-2` (200 val) and `AG-News` (200 test) cross-architecture zero-gradient transfers from `SmolLM2-135M-Instruct` ($d=576$, Llama) into `GPT-2` ($d=768$) and `Pythia-160M` ($d=768$, GPT-NeoX), alongside official `WikiText-2` validation perplexity forgetting vs. Rank-8 LoRA.*

| Benchmark & Method | K-Way Acc | Top-1 (50k) | `WikiText-2` PPL ($\Delta$) | Rec. Labels | Backprop | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SST-2** · Base `GPT-2` | 59.0% | 0.0% | 72.59 (+0.00) | 0 | 0 | 0.00000% |
| **SST-2** · `GPT-2` Random Control (5n) | 46.0% | 46.0% | 73.04 (+0.45) | 0 | 0 | 0.00618% |
| **SST-2** · **`GPT-2` TTL Cross-Arch (`SmolLM2 → GPT-2`)** | **76.5%** | **76.5%** | **72.99 (+0.40)** | **0** | **0** | **0.00618%** |
| **SST-2** · `GPT-2` Same-Model Oracle (0-Grad) | 80.5% | 80.5% | 72.61 (+0.02) | 64 | 0 | 0.00618% |
| **SST-2** · `GPT-2` Rank-8 LoRA (L10–11, AdamW) | 74.5% | 74.5% | 91.23 (+18.63) | 64 | 512 | 0.09860% |
| **SST-2** · Base `Pythia-160M` (GPT-NeoX) | 53.0% | 0.0% | 69.56 (+0.00) | 0 | 0 | 0.00000% |
| **SST-2** · `Pythia-160M` Random Control (5n) | 57.0% | 57.0% | 74.03 (+4.47) | 0 | 0 | 0.00473% |
| **SST-2** · **`Pythia-160M` TTL Cross-Arch (`SmolLM2 → Pythia`)** | **71.5%** | **71.5%** | **71.12 (+1.56)** | **0** | **0** | **0.00473%** |
| **AG-News** · Base `GPT-2` | 64.0% | 0.0% | 72.59 (+0.00) | 0 | 0 | 0.00000% |
| **AG-News** · `GPT-2` Random Control (9n) | 21.5% | 20.0% | 72.37 (−0.22) | 0 | 0 | 0.01112% |
| **AG-News** · **`GPT-2` TTL Cross-Arch (`SmolLM2 → GPT-2`)** | **84.0%** | **83.5%** | **72.37 (−0.22)** | **0** | **0** | **0.01112%** |
| **AG-News** · `GPT-2` Same-Model Oracle (0-Grad) | 80.5% | 80.0% | 72.37 (−0.22) | 80 | 0 | 0.01112% |
| **AG-News** · `GPT-2` Rank-8 LoRA (L10–11, AdamW) | 84.0% | 84.0% | 92.04 (+19.45) | 80 | 640 | 0.09860% |
| **AG-News** · Base `Pythia-160M` (GPT-NeoX) | 50.0% | 0.0% | 69.56 (+0.00) | 0 | 0 | 0.00000% |
| **AG-News** · `Pythia-160M` Random Control (9n) | 44.0% | 44.0% | 69.60 (+0.04) | 0 | 0 | 0.00852% |
| **AG-News** · **`Pythia-160M` TTL Cross-Arch (`SmolLM2 → Pythia`)** | **84.5%** | **84.5%** | **69.60 (+0.04)** | **0** | **0** | **0.00852%** |
| **AG-News** · `Pythia-160M` Same-Model Oracle (0-Grad) | 82.5% | 82.5% | 69.60 (+0.04) | 80 | 0 | 0.00852% |

**Key Observations:**
1. **Beating & Matching Rank-8 LoRA with 0 Gradients and 0 Recipient Labels:** On `SST-2`, TTL beats Rank-8 LoRA (**76.5%** vs. **74.5%**) using **16× fewer modified weights** and **47× less `WikiText-2` forgetting** ($+0.40$ vs. $+18.63$). On `AG-News`, TTL matches LoRA (**84.0%**) with **zero forgetting** ($-0.22$ vs. $+19.45$).
2. **Super-Oracle Cross-Architecture Transfer:** Strikingly, on `AG-News`, zero-label pullback transfer from `SmolLM2-135M` outperforms **both** `GPT-2` (**84.0%** vs. **80.5%**) and `Pythia-160M` (**84.5%** vs. **82.5%**) calibrated directly on their own supervised labels — indicating that `SmolLM2`'s cleaner semantic cluster geometry acts as a superior regularizer when pulled back through $M$.

### 4.2 6-Capability Preservation & Adversarial Forgetting Audit

To verify that surgical edits do not silently harm unrelated capabilities — especially prompts sharing structural formatting (a trailing colon `:`) — we audit `GPT-2` (`AG-News` installed) across **100 official `HellaSwag` validation items**, **25 zero-shot factual completions**, **20 Python code snippets**, **30 `WikiText-2` validation paragraphs**, and **20 adversarial non-target colon-ended prompts** (`\nAnswer:`, `\nFrench:`, `\nSummary:`, `def ...:`).

![6-Capability Preservation and Adversarial Forgetting Check](figures/fig2_capability_preservation.png)
*Figure 2: Unrelated capability preservation on `GPT-2` after installing `AG-News`. TTL preserves Python code, `WikiText-2`, `HellaSwag`, and factual recall while reducing adversarial colon KL drift by **80×** compared to Rank-8 LoRA.*

| Model (`AG-News` Installed on `GPT-2`) | Target `AG-News` | `HellaSwag` (100) | Facts (25) | Python Code PPL | `WikiText-2` PPL | Adv-Colon KL | Colon Agree | False Trig. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` (Untouched) | 64.0% (0.0% T1) | 21.0% | 32.0% | 24.32 | 72.59 | 0.0000 | 100.0% | N/A |
| **TTL Cross-Arch (Std Gate, 9n)** | **84.0%** (83.5%) | **22.0%** | **36.0%** | **23.86** | **72.37** | **0.0258** | **95.0%** | 10.0% (2/20) |
| **TTL Cross-Arch (Hard Gate, 9n)** | **83.5%** (82.0%) | **22.0%** | **36.0%** | **23.86** | **72.37** | **0.0244** | **95.0%** | **5.0% (1/20)** |
| Rank-8 LoRA (640 grads, 80 labels) | 84.0% (84.0%) | 20.0% | 36.0% | **32.25 (+33%)** | **92.04 (+27%)** | **1.9515 (80×)** | **40.0%** | N/A |

Adding just 10 generic unlabeled colon distractors (`Input: ...\nOutput:`, `def helper(x):`) cuts TTL's adversarial false-trigger rate in half (**10.0% → 5.0%**), maintaining **95.0% Top-1 agreement** with Base `GPT-2` while Rank-8 LoRA corrupts **60%** of predictions (`40.0%` agreement) and degrades Python code by **+33%**.

### 4.3 Continual Multi-Task Stacking & Hot-Revert Algebra vs. Sequential LoRA

We test sequential continual learning on a single `GPT-2` checkpoint: install `SST-2` (**20.9 KB** patch, 5 quiet neurons), stack `AG-News` (**47.9 KB** patch, 9 disjoint quiet neurons) on top, and finally hot-revert only `SST-2` — compared against training the same Rank-8 LoRA adapter sequentially on `SST-2` then `AG-News`.

![Continual Multi-Task Stacking vs Sequential LoRA](figures/fig3_continual_stacking_vs_lora.png)
*Figure 3: Sequential continual learning (`SST-2` → `SST-2 + AG-News` → `Revert SST-2`). TTL exhibits **0.0% inter-task forgetting** and **174× less `WikiText-2` forgetting** than Sequential Rank-8 LoRA.*

| Stage (Single `GPT-2` Checkpoint) | `SST-2` (Top-1) | `AG-News` (Top-1) | `WikiText-2` PPL ($\Delta$) | Task-1 Forgetting |
| :--- | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 59.0% (0.0%) | 64.0% (0.0%) | 72.59 (+0.00) | N/A |
| TTL Stage 1 (`SST-2`, 20.9 KB, 5n) | 76.5% (76.5%) | 64.0% (0.0%) | 72.72 (+0.13) | N/A |
| **TTL Stage 2 (`SST-2 + AG-News`, 14n = 0.017%)** | **76.5% (76.5%)** | **83.5% (82.5%)** | **72.81 (+0.22)** | **0.0% (Zero!)** |
| TTL Stage 3 (`git revert SST-2` in 92.6 ms) | 59.0% (0.0%) | 83.5% (82.5%) | 72.68 (+0.09) | *(reverted)* |
| Seq. LoRA Stage 1 (`SST-2`, 512 grads) | 74.5% (74.5%) | 65.0% (0.0%) | 91.23 (+18.63) | N/A |
| Seq. LoRA Stage 2 (`+AG-News`, 1,152 grads) | **51.0% (51.0%)** | 82.0% (82.0%) | **110.85 (+38.26)** | **−23.5% (Collapsed)** |

### 4.4 Modern Bias-Free SwiGLU Bidirectional Transfer (`Qwen2.5-0.5B` ↔ `SmolLM2-135M`)

We evaluate our bias-free $(K+1)$-neuron SwiGLU compiler bidirectionally between `Qwen/Qwen2.5-0.5B` ($494\text{M}$ params, 24L, $d=896$, vocab $151{,}936$) and `HuggingFaceTB/SmolLM2-135M` ($135\text{M}$ params, 30L, $d=576$, vocab $49{,}152$) on official `AG-News` and `WikiText-2`.

![Modern Bias-Free SwiGLU Bidirectional Transfer](figures/fig4_modern_swiglu_bidirectional.png)
*Figure 4: Bidirectional bias-free SwiGLU + RMSNorm transfer using only **5 quiet neurons** ($0.0027\%$–$0.0064\%$ of weights, zero biases, zero gradients, zero labels on either recipient).*

| Direction & Method (Official `AG-News` + `WikiText-2`) | K-Way Acc | Full-Vocab Top-1 | `WikiText-2` PPL ($\Delta$) | Rec. Labels | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B` ($d=896$) → `SmolLM2-135M` Base ($d=576$, 5n)** | | | | | |
| Base `SmolLM2-135M` | 65.5% | 0.0% | 39.43 (+0.00) | 0 | 0.00000% |
| Random Control (5 bias-free SwiGLU neurons) | 30.0% | 5.0% | 39.42 (−0.01) | 0 | 0.00642% |
| **TTL Cross-Arch (`Qwen2.5 → SmolLM2`, 5n)** | **84.0%** | **31.5%** | **39.42 (−0.011)** | **0** | **0.00642%** |
| Same-Model Oracle (`SmolLM2`, 5n) | 85.0% | 34.5% | 39.42 (−0.011) | 80 | 0.00642% |
| **`SmolLM2-135M` ($d=576$) → `Qwen2.5-0.5B` Base (494M, $d=896$, 5n)** | | | | | |
| Base `Qwen2.5-0.5B` (vocab 151,936) | 57.5% | 0.0% | 26.59 (+0.00) | 0 | 0.00000% |
| Random Control (5 bias-free SwiGLU neurons) | 29.2% | 16.7% | 26.60 (+0.002) | 0 | 0.00272% |
| **TTL Cross-Arch (`SmolLM2 → Qwen2.5`, 5n)** | **77.5%** | **64.2%** | **26.60 (+0.001)** | **0** | **0.00272%** |
| Same-Model Oracle (`Qwen2.5`, 5n) | 81.7% | 60.8% | 26.60 (+0.001) | 80 | 0.00272% |

Without a single bias weight, the implicit constant vector $u_{\text{task}}$ achieves empirical stability $\text{std} = 0.0024$ (`SmolLM2`) and $0.0014$ (`Qwen2.5`), enabling clean bias-free gating (`task +21.5` vs. `neutral p99.5 <= -11.2`) and near-identical `WikiText-2` perplexity ($\Delta = -0.011$ and $+0.001$). Notably, `SmolLM2 → Qwen2.5` reaches **64.2% strict 151,936-vocab Top-1**, surpassing even `Qwen2.5`'s own oracle (60.8%).

### 4.5 Autonomous LLM Weight-Space Editor Verification
Running [`agent.py`](../agent.py) (`--provider demo`) on `SmolLM2-135M-Instruct → GPT-2` (`AG-News`, stratified 80-item fast audit) verified a complete 10-turn autonomous engineering loop with zero human intervention: inspecting both models, probing 4 donor layers and selecting Layer 28 (`donor_cv = 88.8%`), locating 9 quiet neurons, patching `GPT-2` (**57.5% → 80.0%**, Top-1 **0.0% → 80.0%**, `WikiText-2` $\Delta = -0.180$), catching **10.0%** adversarial colon false triggers, **autonomously rolling back**, recompiling with `hardened_gate=True` to cut false triggers to **5.0%** with zero accuracy loss, and exporting a `47.93 KB` `.ttlpatch.npz`.

---

## 5. Failure Modes, Honest Boundaries, and Limitations

Rigorous evaluation requires stating clearly where a paradigm breaks down:

1. **Negative Result — Single-Layer Generative Behavioral Pushforward (`Smoke Test C, Part C3`):** Attempting to transfer zero-label instruction-following behavior by extracting $\Delta_A = \mathbb{E}[h_{\text{Instruct}} - h_{\text{Base}}]$ from `SmolLM2-135M-Instruct` minus `SmolLM2-135M-Base` and pushing it forward into a single quiet Layer-11 neuron of `GPT-2` failed to improve 20 unseen factual Q&A prompts (greedy EM remained **5.0% → 5.0%**, answer log-prob $-5.350 \to -5.306$). Inspection revealed two mechanistic causes: (i) on unformatted `"Question: ...\nAnswer:"` prompts lacking ChatML tags, `SmolLM2-Instruct` scored lower than `SmolLM2-Base` (30% vs. 70%), and (ii) base `GPT-2` exhibited mid-layer copying loops (*"The capital of France is the capital of France."*). Single-layer final-MLP compilation excels at **readout, classification, and routing transfers** where semantic features already exist in the recipient's manifold, whereas curing mid-layer generative loops or injecting new multi-step algorithms requires **multi-layer and attention-circuit weight edits**.
2. **Template Sensitivity on Strict Top-1:** Because the context gate keys off prompt-template geometry to guarantee zero forgetting on normal prose, unseen paraphrased templates maintain high binary/K-way separability (e.g., 88.3% on `"Customer feedback: ...\nVerdict:"` in Smoke Test A vs. 75.0% for AdamW) while exhibiting reduced strict 50k-vocab Top-1 firing (16.7% vs. 65.0%). Multi-template unlabeled gate calibration is a direct remedy.
3. **Model Scale & Live Frontier Editor Benchmarks:** Our experiments validate 4 model families up to `494M` parameters on CPU and verify the autonomous agent protocol via a deterministic reasoning policy (`--provider demo`) to keep full reproduction cost at \$0. Scaling to `1B–8B` models (`Qwen2.5-3B`, `Llama-3.2`, `Gemma-3`) on GPU and benchmarking live frontier LLM editors (`Gemini`, `GPT`, `Claude`) are immediate next steps.

---

## 6. Conclusion

Transferless Transfer Learning demonstrates that neural network weights need neither gradient descent nor architectural homogeneity to transfer capabilities cleanly. By combining unsupervised cross-architecture linear translation with quiet-neuron Differential GELU and Bias-Free SwiGLU circuits, we transplant multi-class capabilities across four incompatible LLM families (`GPT-2`, `Pythia-160M`, `SmolLM2-135M`, `Qwen2.5-0.5B`) with **0 gradients**, **0 recipient labels**, **0.0% continual inter-task forgetting**, **80× lower adversarial drift than Rank-8 LoRA**, and **kilobyte-scale reversible patches**. We view TTL as a concrete step toward modular, inspectable, version-controlled weight-space software engineering.

---

## References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* arXiv:2406.11717.
- Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., et al. (2021). *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP 2021.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). *The Platonic Representation Hypothesis.* ICML 2024.
- Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). *Editing Models with Task Arithmetic.* ICLR 2023.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and Editing Factual Associations in GPT.* NeurIPS 2022.
- Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (Nov 2026). *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.* MIT CSAIL.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). *TIES-Merging: Resolving Interference When Merging Models.* NeurIPS 2023.
- Concurrent WSP Preprints (Nov 2026): *Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models* (`arXiv:2611.26841`); *WeightCode: Installing New Capabilities into Neural Networks* (`arXiv:2611.25476`).
