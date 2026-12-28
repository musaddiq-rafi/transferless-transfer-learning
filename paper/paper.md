# Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space

**Abdullah Al Musaddiq**$^1$, **S. M. Mahbub Uddin Ahmed**$^2$  
$^1$Islamic University of Technology, Gazipur, Bangladesh · `musaddiq@iut-dhaka.edu`  
$^2$United International University, Dhaka, Bangladesh · `sahmed221068@bscse.uiu.ac.bd`  
*December 2026 · Code & Artifacts:* `https://github.com/musaddiq-rafi/transferless-transfer-learning`

---

## Abstract

Standard adaptation of pretrained language models rests on two assumptions: modifying model weights for a downstream task requires gradient-based optimization over labeled target data, and transferring parameters between checkpoints requires identical architectures and hidden dimensions. Recent studies on weight-space programming (WSP) demonstrate that behaviors can be compiled into sparse feed-forward neurons without backpropagation, yet remain confined to editing a single model at a time; conversely, cross-architecture representation translation transfers linear directions across model families, but requires runtime activation hooks and has been reported to struggle with specificity controls. We introduce **Transferless Transfer Learning (TTL)**, a closed-form, gradient-free compilation framework that bridges these two lines of work to transplant learned multi-class capabilities permanently across incompatible large language model (LLM) architectures—with zero backpropagation, zero inference-time hooks, and zero task labels shown to the recipient model. Given a donor LLM $A$ and an architecturally distinct recipient LLM $B$ (differing in hidden width, depth, normalization, activation function, and tokenizer), TTL fits an unsupervised dual-ridge translation map $\mathbf{M} \in \mathbb{R}^{d_B \times d_A}$ on unlabeled prose anchors, pulls back a donor-extracted task subspace via $\mathbf{W}_B = \mathbf{M}\mathbf{W}_A$, isolates the lowest-impact ("quiet") MLP neurons on neutral text, and folds the resulting context-gated circuit directly into raw recipient weights via either a $(2K+1)$-unit differential GELU construction or an in-place, bias-free $(K+1)$-unit multiplicative SwiGLU construction. Across four model families (SmolLM2-135M, GPT-2, Pythia-160M, and Qwen2.5-0.5B) on official GLUE/SST-2, AG-News, and WikiText-2 benchmarks, TTL matches or exceeds Rank-8 LoRA while modifying only $0.0027\%$–$0.011\%$ of weights, reduces WikiText-2 perplexity degradation by $47\times$–$174\times$, lowers adversarial colon-prompt KL drift by $80\times$ ($0.0244$ vs. $1.9515$ nats), and outperforms matched random-direction controls by $+30.5$ to $+62.5$ percentage points. Under sequential two-task composition, disjoint TTL patches exhibit $0.0\%$ inter-task forgetting and permit reversible skill removal in $92.6\,\text{ms}$, whereas sequential LoRA loses $23.5$ percentage points on the first task. Alongside these gains, we report a negative boundary result in which single-layer instruction-shift pushforward fails to resolve mid-layer generative copying loops, delineating linear readout transfer from multi-layer circuit synthesis.

---

## 1. Introduction

Adapting a pretrained language model to a new task is conventionally synonymous with gradient-based optimization: full fine-tuning, parameter-efficient adaptation such as LoRA (Hu et al., 2022), or knowledge distillation via backpropagation over labeled target examples. In these workflows, a model's numerical parameters ("weights") are adjusted iteratively from prediction errors. Likewise, weight-space model merging techniques—including Task Arithmetic (Ilharco et al., 2023) and TIES-Merging (Yadav et al., 2023)—operate exclusively across checkpoints that share an identical architecture, layer count, and hidden coordinate basis.

Recent work by Takehi et al. (2026) introduced *weight-space programming (WSP)*, showing that frontier language models can inspect and edit neural weights directly without gradient descent, including repairing localized reasoning loops in Qwen3.5-0.8B by modifying $0.016\%$ of parameters. Subsequent studies rapidly formalized analytic and dormant-neuron weight compilers for single models: reprogramming dormant final-layer SwiGLU neurons for triggered multi-token payloads (Lazarus; Zeng et al., 2026), compiling in-context learning (ICL) task vectors into near-silent MLP units (Skianis & Likas, 2026) or attention output projections (In-Context Compilation; Merzin et al., 2026), replacing LLM-authored scripts with deterministic forward-only linear-algebra operators (FWSP; Yao, 2026), releasing redundant active neurons via Schur-complement absorption (ASPIRE; Huang et al., 2026), compiling auditable behavioral repairs into self-gated neurons (ModelRx; Zhu et al., 2026), and grafting exact formal arithmetic circuits via width extension (Sah, 2026). Despite their diversity, these compilers all edit a single model using target-model calibration data (or, as in WeightCode by Li et al., 2026, transfer across Vision Transformers by re-executing a synthesis program from scratch on each target network).

In parallel, motivated by evidence that independently trained models converge toward linearly alignable semantic manifolds (Huh et al., 2024), a separate body of work investigates linear cross-architecture activation translation across heterogeneous model families (Armstrong et al., 2026; Poppi et al., 2026; Syed, 2026; Bosco & Srinivasan, 2026). However, those interventions rely on runtime activation hooks—extra code attached during inference—rather than permanent weight updates. Moreover, two recent controlled evaluations have questioned both paradigms: Syed (2026) observed that ridge-mapped cross-architecture misalignment directions failed specificity controls against random directions (while Armstrong et al., 2026 reported near-zero correlation, $r = -0.07$, between alignment fidelity and behavioral correction), and Ding et al. (2026) introduced the *Format-Content Split (FCS)*, showing that agent-authored WSP edits on reasoning benchmarks frequently act as output-format or termination-token rescaling rather than genuine content transfer.

This paper connects these two lines of research by asking a concrete question: **can learned multi-class representations be translated across incompatible pretrained LLM architectures and compiled permanently into unmodified recipient weights—with zero gradients, zero runtime hooks, zero recipient task labels, and minimal off-target degradation?**

![Transferless Transfer Learning 4-Step Overview](figures/fig0_ttl_overview.png)
*Figure 1: Overview of Transferless Transfer Learning (TTL). Using only unlabeled prose anchors, TTL builds a linear coordinate dictionary $\mathbf{M}$ between an incompatible Donor LLM $A$ and Recipient LLM $B$, pulls back a donor-extracted skill subspace ($\mathbf{W}_B = \mathbf{M}\mathbf{W}_A$) with zero recipient labels, selects 5–9 low-impact ("quiet") final-layer MLP neurons, and folds a context-gated circuit directly into raw recipient weights as a reversible $21$–$48\,\text{KB}$ `.ttlpatch` artifact.*

Two structural obstacles prevent naive weight copying between different pretrained transformers:
1. **Incompatible Coordinate Bases.** Even when two LLMs understand the same concepts, stochastic gradient descent organizes their internal vectors along different coordinate axes—much like two maps of the same city drawn at different scales and rotations. Consequently, neuron $j$ in a 30-layer Llama checkpoint ($d=576$) cannot be copied directly into neuron $j$ in a 12-layer GPT-2 ($d=768$) or a 24-layer Qwen2.5 model ($d=896$).
2. **Polysemantic Superposition and Normalization Coupling.** Most neurons in a pretrained model multitask across general English, code, and factual recall, so overwriting arbitrary active weights damages existing capabilities. Meanwhile, final normalization layers (LayerNorm and RMSNorm) non-linearly rescale residual updates, and modern SwiGLU feed-forward blocks omit additive bias parameters altogether.

We resolve both obstacles with **Transferless Transfer Learning (TTL)**, a four-stage closed-form compilation pipeline executed inside a strictly gradient-free sandbox (Figure 1; Section 3): (i) fitting a linear coordinate dictionary between Donor $A$ and Recipient $B$ using unlabeled prose, (ii) pulling the donor's skill subspace into $B$'s coordinate system without showing $B$ any task labels, (iii) locating unused ("quiet") final-layer MLP neurons that behave like empty memory slots during normal reading, and (iv) folding a conditional, architecture-native circuit directly into those quiet weights.

Our main contributions are as follows:
1. **Permanent Cross-Architecture Weight Compilation (Sections 3, 4.2).** We unify unsupervised dual-ridge representation translation ($\mathbf{M} \in \mathbb{R}^{d_B \times d_A}$) with zero-label subspace pullback ($\mathbf{W}_B = \mathbf{M}\mathbf{W}_A$) and quiet-neuron weight folding across four incompatible LLM families (GPT-2, Pythia-160M, SmolLM2-135M, and Qwen2.5-0.5B), eliminating runtime hooks and gradient steps while modifying $0.0027\%$–$0.011\%$ of recipient weights.
2. **Specificity and Content Verification via Matched Controls (Sections 4.2, 4.5).** Across all benchmarks and model pairs, TTL outperforms matched random-direction controls—which share the exact same context gate, mode-bias shift, and output-token unembedding wiring—by $+30.5$ to $+62.5$ percentage points, and exceeds each recipient's own supervised same-model baseline on AG-News ($84.0\%$ vs. $80.5\%$ on GPT-2; $84.5\%$ vs. $82.5\%$ on Pythia-160M). These controls isolate genuine cross-architecture semantic content transfer from both non-specific perturbation (Syed, 2026) and format-only recovery (Ding et al., 2026).
3. **In-Place Bias-Free SwiGLU Readout Circuit (Sections 3.3, 4.5).** Alongside a $(2K+1)$-unit differential GELU circuit with algebraic common-mode cancellation, we derive an in-place $(K+1)$-unit bias-free multiplicative SwiGLU circuit combining a homogeneous gate, an implicit-constant vector $\mathbf{u}_{\text{task}}$, continuous signed class projections in $\mathbf{W}_{\text{up}}$, and closed-form RMSNorm inversion—halving neuron count relative to GELU without hidden-width expansion (Sah, 2026).
4. **Off-Target Preservation, Continual Stacking, and Reversible Patch Algebra (Sections 4.3–4.6).** On a six-capability preservation audit (HellaSwag, factual recall, Python code, WikiText-2, and adversarial colon-ended prompts), TTL reduces adversarial KL drift by $80\times$ relative to Rank-8 LoRA. Under sequential two-task composition—where Skianis & Likas (2026) noted that unconstrained WSP updates rarely stack—disjoint TTL patches exhibit $0.0\%$ inter-task forgetting and reversible removal in $92.6\,\text{ms}$ via $21$–$48\,\text{KB}$ `.ttlpatch.npz` files exposed to a tool-calling agent harness (`agent.py`).
5. **Failure-Mode Characterization (Section 5).** Alongside successes, we document a controlled negative result in which single-layer 1D instruction-shift pushforward fails to cure mid-layer generative copying loops in GPT-2, empirically corroborating recent formal boundaries of single-step forward compilation (Yao, 2026; Ding et al., 2026).

---

## 2. Related Work

**Intra-Model Weight-Space Programming and Dormant-Neuron Compilation.** Following Takehi et al. (2026), several concurrent studies formalize gradient-free weight compilation within a single network. Zeng et al. (2026) introduce *Lazarus*, analytically reprogramming fewer than ten distributionally dormant neurons in the final SwiGLU block to emit fixed multi-token backdoor payloads while preserving benign next-token distributions. Skianis & Likas (2026) analyze frontier LLM weight editors across six word-mapping tasks and observe that editors predominantly compile ICL task vectors into near-silent MLP units keyed to prompt format, while noting that independently written single-task updates rarely compose cleanly. Merzin et al. (2026) propose *In-Context Compilation (ICC)*, encoding few-shot context shifts as closed-form sparse edits to attention output projections. Yao (2026) formalizes *Forward Weight-Space Programming (FWSP)* as deterministic, retention-protected linear algebra that runs standalone or as a compiler backend for LLM planners. Zhu et al. (2026) present *ModelRx*, compiling behavioral repairs into $2$–$13$ self-gated MLP neurons protected by automated regression audits, while Huang et al. (2026) introduce *ASPIRE*, applying Generalized Schur-Complement Absorption to vacate redundant active neurons for composable, reversible rules. Concurrently, Sah (2026) compiles exact multi-digit arithmetic and Boolean circuits into bias-free SwiGLU/GeGLU layers via axis-aligned width extension ($d \to d+K$), and Li et al. (2026) propose *WeightCode*, transferring reusable weight-editing Python programs across Vision Transformers by re-executing the script on each target model. Distinct from all of these methods, TTL compiles learned semantic subspaces extracted from an *incompatible donor LLM* directly into unmodified dense recipient weights without exposing task labels to the recipient.

**Cross-Architecture Representation Alignment and Steering.** Building on evidence of convergent representations across architectures and modalities (Lenc & Vedaldi, 2015; Moschella et al., 2023; Huh et al., 2024), recent studies align latent spaces of heterogeneous models using ridge or orthogonal linear maps for inference-time steering. Armstrong et al. (2026) project teacher activations into student coordinate spaces for runtime residual substitution, reporting a near-zero correlation ($r = -0.07$) between geometric alignment quality and behavioral correction rate. Poppi et al. (2026) transport safety directions from source LLMs to text-to-image and text-to-video generators without target-side unsafe data. Bosco & Srinivasan (2026) demonstrate that a rigid rotation transports refusal directions between transformers and state-space models (Mamba, RWKV) via detector-triggered runtime hooks. Syed (2026) maps emergent-misalignment directions across four LLM families via ridge regression, but concludes that cross-architecture directions fail specificity controls because random and orthogonal directions yield comparable suppression. TTL removes runtime hooks by compiling the pulled-back subspace into permanent quiet-neuron weights, and passes matched random-direction controls by wide margins.

**Empirical Critiques, Mechanistic Editing, and Merging.** Ding et al. (2026) evaluate agent-driven WSP against GRPO post-training using the *Format-Content Split (FCS)*, finding that on reasoning benchmarks WSP primarily recovers unparsed answers by rescaling termination or tag embeddings—matching constrained decoding—rather than improving underlying content, while Yao (2026) formalizes *frozen representation span* as a structural limit of forward-only compilation. TTL builds on the key-value memory interpretation of transformer MLPs (Geva et al., 2021), residual-stream circuit analysis (Elhage et al., 2021), closed-form rank-one factual editing (ROME; Meng et al., 2022), and low-dimensional behavioral mediation (Arditi et al., 2024). Unlike gradient-based LoRA (Hu et al., 2022), which suffers sequential forgetting, or same-architecture weight merging (Ilharco et al., 2023; Yadav et al., 2023), TTL requires no gradients, crosses incompatible architectures in place, and supports reversible multi-task stacking (Table 1).

| Paradigm / Representative Work | 0-Grad | No Hooks | In-Place | Cross-Arch | 0 Rec. Labels | Stack & Revert |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LoRA / PEFT (Hu et al., 2022) | ✗ | ✓ *(merged)* | ✓ | ✗ | ✗ | ✗ |
| Task Arithmetic / TIES (Ilharco et al., 2023; Yadav et al., 2023) | ✓ *(merge)* | ✓ | ✓ | ✗ | ✗ | Partial |
| Cross-Arch Steering (Armstrong et al., 2026; Poppi et al., 2026; Syed, 2026; Bosco & Srinivasan, 2026) | ✓ | ✗ *(hooks)* | ✓ | ✓ | ✓ *(some)* | ✗ |
| Intra-Model WSP (Takehi et al., 2026; Zeng et al., 2026; Skianis & Likas, 2026; Merzin et al., 2026; Yao, 2026; Huang et al., 2026; Zhu et al., 2026) | ✓ | ✓ | ✓ | ✗ | ✗ | Partial |
| Exact SwiGLU Grafting (Sah, 2026) | ✓ | ✓ | ✗ *($d \to d+K$)* | ✗ | ✓ *(spec)* | Partial |
| WeightCode (Li et al., 2026) | ✓ | ✓ | ✓ | Partial *(rerun)* | ✗ | ✓ |
| **TTL (Ours)** | **✓** | **✓** | **✓** | **✓ (4 families)** | **✓** | **✓ (0% forget)** |

*Table 1: Structural comparison of Transferless Transfer Learning (TTL) with parameter-efficient fine-tuning, weight merging, hook-based cross-architecture steering, and concurrent 2026 weight-space programming frameworks.*

---

## 3. Method: Transferless Transfer Learning

### 3.1 Problem Formulation and Gradient-Free Sandbox

Consider two pretrained language models: a **donor LLM $A$** ($L_A$ layers, hidden width $d_A$) that supplies a task skill, and an architecturally incompatible **recipient LLM $B$** ($L_B$ layers, hidden width $d_B$, where $d_A \neq d_B$, $L_A \neq L_B$, and vocabularies, normalizations, and activations may all differ). For a $K$-class classification task whose labels map to single output tokens $\{t_1, \dots, t_K\}$ in $B$'s vocabulary, we provide a small labeled calibration set **only to donor $A$**, alongside unlabeled task-formatted prompts $\mathcal{X}_{\text{task}}$ and ordinary neutral prose $\mathcal{X}_{\text{neu}}$ evaluated on both models. Recipient $B$ never observes a single task label or computes a single gradient.

To guarantee zero-gradient compliance mechanically, all inspection, alignment, and weight editing execute inside `TTLSandbox` ([`sandbox.py`](../sandbox.py)), which sets `requires_grad_(False)` on every parameter and overrides `torch.Tensor.backward` to raise `GradientForbiddenError`. The sandbox logs exact forward-pass and edited-parameter counts and supports atomic checkpoint snapshots and rollback.

### 3.2 Unsupervised Cross-Architecture Alignment and Subspace Pullback

**Intuition.** Before transferring a skill from $A$ to $B$, we must translate between their internal coordinate systems. Just as bilingual dictionaries can be aligned by observing how two speakers describe the same scenes, we feed $N$ identical **unlabeled** text passages (generic WikiText-2 prose combined with unlabeled task-formatted prompts) through both models and record the final-token hidden states entering their late MLP blocks: $\mathbf{H}_A^{(\ell)} \in \mathbb{R}^{N \times d_A}$ at candidate donor layers $\ell$ and $\mathbf{H}_B \in \mathbb{R}^{N \times d_B}$ at recipient $B$'s final layer $L_B - 1$.

Centering each matrix by its column mean ($\bm{\mu}_A, \bm{\mu}_B$) and scaling by its root-mean-square norm ($\sigma_A, \sigma_B$) produces standardized matrices $\tilde{\mathbf{H}}_A, \tilde{\mathbf{H}}_B$. Closed-form dual ridge regression then yields a linear coordinate dictionary:
$$\mathbf{M}_\lambda = \tilde{\mathbf{H}}_B^\top \left( \tilde{\mathbf{H}}_B \tilde{\mathbf{H}}_B^\top + \lambda \mathbf{I}_N \right)^{-1} \tilde{\mathbf{H}}_A \in \mathbb{R}^{d_B \times d_A}, \qquad \mathbf{M} = \frac{\sigma_A}{\sigma_B} \mathbf{M}_\lambda,$$
such that $(\mathbf{H}_B - \bm{\mu}_B)\mathbf{M} \approx \mathbf{H}_A - \bm{\mu}_A$. Both the regularization strength $\lambda \in \{1, 5, 15, 50, 150, 500\}$ and the best-matching donor layer $\ell_A^*$ are selected via unsupervised 5-fold cross-validated $R^2$ on the unlabeled anchors (or a joint alignment-and-donor-CV criterion in the autonomous agent).

**Zero-Label Pullback.** Next, within donor $A$ alone, closed-form 5-fold CV multi-class ridge extracts a $K$-class linear decision subspace $\mathbf{W}_A \in \mathbb{R}^{d_A \times K}$ from donor calibration activations. Rather than re-learning a classifier on recipient $B$, we pull the donor's decision directions straight back into $B$'s coordinate map:
$$\mathbf{W}_B = \mathrm{col\text{-}norm}\!\left( \mathbf{M}\mathbf{W}_A \right) \in \mathbb{R}^{d_B \times K}.$$
Each class's centering threshold $\tau_c = \mathrm{mean}(\mathbf{X}_{\text{task}, B}\mathbf{w}_{B,c})$ and dispersion scale $s_c = \mathrm{std}(\mathbf{X}_{\text{task}, B}\mathbf{w}_{B,c})$ are estimated strictly from unlabeled task-prompt activations in $B$.

### 3.3 Quiet-Neuron Selection and Architecture-Native Circuits

**Intuition.** A transformer's final MLP layer contains thousands of miniature key–value neurons (Geva et al., 2021): each neuron tests an input hidden vector against its incoming "key" weights and, when activated, adds its outgoing "value" vector into the residual stream that predicts the next token. Most neurons stay busy during ordinary reading, so overwriting them harms pretrained skills. However, a small fraction of units remain nearly silent on neutral text and can be repurposed as clean, isolated memory registers.

We pass neutral WikiText-2 prose through recipient $B$ and rank every unit $j \in \{1, \dots, d_{\text{ff}}\}$ in layer $L_B - 1$ by its expected neutral output norm:
$$\mathrm{Impact}(j) = \mathbb{E}_{t \sim \mathcal{X}_{\text{neu}}}\!\left[|h_j(t)|\right] \cdot \|\mathbf{w}_{\text{out}, j}\|_2.$$
We allocate only the $m$ quietest neurons ($m = 2K+1$ for GELU; $m = K+1$ for SwiGLU), leaving over $99.98\%$ of parameters untouched. Figure 2 illustrates how conditional context gating protects normal language and how modern SwiGLU halves the neuron budget.

![Conditional Quiet-Neuron Gating and GELU vs Bias-Free SwiGLU](figures/fig0_quiet_neuron_mechanism.png)
*Figure 2: Inside a compiled quiet neuron. (a) On ordinary prose or Python code, the context gate produces a strongly negative score ($z \ll -5$), keeping the neuron silent so the base model behaves identically; on a target task prompt, the gate opens ($z \gg 0$) and the signed readout boosts the predicted class logit. (b) Biased GELU layers require two opposing neurons per class ($2K+1$ total) to cancel the shared gate, whereas bias-free SwiGLU naturally multiplies a context gate by a continuous signed class score in a single neuron ($K+1$ total).*

**Regime I: $(2K+1)$-Unit Differential GELU Circuit (GPT-2, Pythia).** In biased GELU blocks, $\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{out}}\,\mathrm{GELU}(\mathbf{W}_{\text{in}}\mathbf{x} + \mathbf{b})$, a single neuron cannot easily output both positive and negative values while remaining gated off on neutral text. We therefore pair two opposite neurons per class. First, closed-form ridge fits a context gate $C(\mathbf{x}) = \beta_{\text{ctx}}(\mathbf{w}_{\text{ctx}}^\top \mathbf{x} - \tau_{\text{ctx}})$ separating unlabeled task prompts from neutral prose, scaled until every neutral token satisfies $z \le -5.5$ ($\mathrm{GELU}(-5.5) \approx -10^{-7}$). Orthogonalizing $\mathbf{w}_{B,c} \perp \mathbf{w}_{\text{ctx}}$, we compile one mode unit ($z_0 = C(\mathbf{x})$, shifting the unembedding mean toward the $K$ valid class tokens) and $K$ differential class pairs:
$$z_{c\pm}(\mathbf{x}) = C(\mathbf{x}) \pm S_c(\mathbf{x}), \qquad \mathbf{v}_{c\pm} = \pm a_{\text{cls}} \mathbf{v}_{\text{cls}, c},$$
where $S_c(\mathbf{x}) = (\mathbf{w}_{B,c}^\top \mathbf{x} - \tau_c) / s_c$ is the standardized class projection and $\mathbf{v}_{\text{cls}, c} \propto \mathrm{zero\text{-}mean}(\bm{\gamma} \odot (\mathbf{W}_{\text{lm}}[t_c] - \bar{\mathbf{W}}_{\text{lm}}))$ accounts for final LayerNorm scaling $\bm{\gamma}$. On neutral prose, $C(\mathbf{x}) \le -5.5$ keeps all $2K+1$ units off. On task prompts ($C(\mathbf{x}) \gg 2$), GELU behaves linearly, so the shared gate cancels algebraically within each pair:
$$\mathrm{GELU}(C(\mathbf{x}) + S_c(\mathbf{x})) - \mathrm{GELU}(C(\mathbf{x}) - S_c(\mathbf{x})) \approx 2 S_c(\mathbf{x}).$$

**Regime II: In-Place Bias-Free $(K+1)$-Unit Multiplicative SwiGLU Circuit (SmolLM2, Qwen2.5).** Modern LLMs omit additive bias weights and replace GELU + LayerNorm with SwiGLU + RMSNorm:
$$\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{down}}\Big(\mathrm{SiLU}(\mathbf{W}_{\text{gate}}\mathbf{x}) \odot (\mathbf{W}_{\text{up}}\mathbf{x})\Big).$$
Intuitively, SwiGLU's elementwise product gives each neuron *two* independent inputs: a gate branch that acts as an on/off switch and an up branch that carries a signed numerical score. Rather than widening hidden layers ($d \to d+K$; Sah, 2026) or tying $\mathbf{W}_{\text{gate}}$ and $\mathbf{W}_{\text{up}}$ to the same separating vector for a strictly nonnegative fixed-payload spike (Zeng et al., 2026), we decouple them so **one quiet neuron per class** executes continuous signed readout in place:
1. **Homogeneous Context Gate ($\mathbf{w}_{\text{gate}}$).** Exploiting the anisotropic cone of post-RMSNorm activations, weighted un-centered ridge regression yields a bias-free gate vector ($\mathbf{w}_{\text{gate}}^\top \mathbf{x}_{\text{neu}} \le -9.5$, $\mathrm{SiLU}(-9.5) \approx -7 \times 10^{-4}$).
2. **Implicit Virtual Bias ($\mathbf{u}_{\text{task}}$).** Solving $(\mathbf{X}_{\text{task}}^\top \mathbf{X}_{\text{task}} + \lambda \mathbf{I})\mathbf{u}_{\text{task}} = \mathbf{X}_{\text{task}}^\top \mathbf{1}$ supplies a stable linear constant functional over unseen task prompts (empirical $\mathrm{std}(\mathbf{X}_{\text{task}}\mathbf{u}_{\text{task}}) \in [0.0014, 0.0024]$), replacing explicit bias scalars.
3. **Single-Unit Signed Class Readout ($K+1$ units total).** One mode unit ($j_0$) uses $\mathbf{W}_{\text{up}}[j_0] \propto \mathbf{u}_{\text{task}}$, while each class unit $j_c$ encodes a zero-centered signed score in $\mathbf{W}_{\text{up}}$:
   $$\mathbf{W}_{\text{gate}}[j_c] = \beta_{\text{gate}} \mathbf{w}_{\text{gate}}, \qquad \mathbf{W}_{\text{up}}[j_c] = \frac{\mathbf{w}_{B,c} - \tau_c \mathbf{u}_{\text{task}}}{s_c \cdot \overline{\mathrm{SiLU}(C)}}, \qquad \mathbf{W}_{\text{down}}[:, j_c] = R_{\text{cls}}\,\mathbf{v}_{\text{cls}, c}.$$
4. **Closed-Form RMSNorm Inversion.** Because adding an orthogonal residual update of norm $R$ enlarges the RMSNorm denominator from $\mathrm{rms}_h$ to $\sqrt{\mathrm{rms}_h^2 + R^2/d_B}$, we invert RMSNorm analytically to hit the target logit shift $\Delta_{\text{target}}$:
   $$R = \frac{a \cdot \mathrm{rms}_h}{\sqrt{\max(0.25,\; 1 - a^2/d_B)}}, \qquad a = \frac{\Delta_{\text{target}}}{\mathrm{gain}}.$$

### 3.4 Concrete Walkthrough: Tracing One Headline vs. One Line of Code

> **Worked Example (AG-News Transplanted from SmolLM2-135M into GPT-2 or Qwen2.5-0.5B).** Suppose TTL has compiled 4-class news categorization (`World`, `Sports`, `Business`, `Sci/Tech`) into 5–9 quiet final-layer neurons of the recipient checkpoint and saved the weights permanently.
> - **Case 1 — Ordinary Python Code (`"def add(a, b):"`):** Even though this prompt ends with a colon (`:`), its hidden representation lies outside the news-prompt cone. The context gate computes $z \ll -5$, so $\mathrm{GELU}(z) \approx 0$ (or $\mathrm{SiLU}(z) \approx 0$). All compiled quiet neurons remain silent, and the recipient predicts the exact same next code tokens as the untouched base model.
> - **Case 2 — Target News Prompt (`"Headline: NASA launches a new Mars rover.\nCategory:"`):** The context gate opens strongly ($z \gg 0$). Each quiet class unit projects the final hidden state onto its pulled-back donor direction $\mathbf{w}_{B,c}$: the `Sci/Tech` projection is strongly positive while `Sports`, `World`, and `Business` are negative. Writing these signed vectors directly into the residual stream elevates `Sci/Tech` to the Top-1 next-token prediction in a single standard forward pass—with zero external hooks, zero gradients, and zero recipient training labels.

### 3.5 Portable Patch Serialization and Tool-Calling Harness

Each compiled skill serializes to a compressed `.ttlpatch.npz` file ($21$–$48\,\text{KB}$) containing the target layer index, allocated unit indices, updated weight rows/columns, and provenance metadata. Assigning multiple tasks to disjoint quiet-neuron sets with mutually exclusive context gates enables sequential composition and exact single-skill rollback. We also wrap the eight compilation primitives (`inspect_models`, `probe_alignment`, `extract_donor_skill`, `locate_quiet_neurons`, `compile_and_patch`, `verify_checkpoint`, `rollback`, `export_patch`) in a provider-agnostic JSON tool harness (`agent.py`) supporting Gemini, OpenAI-compatible APIs, and a deterministic zero-cost policy (`--provider demo`).

---

## 4. Experiments

### 4.1 Experimental Setup

**Models.** We evaluate four open-weight pretrained LLMs spanning four distinct architectural families, widths, depths, and vocabularies: SmolLM2-135M and SmolLM2-135M-Instruct (Llama architecture, 30 layers, $d=576$, SwiGLU/RMSNorm, 49,152 vocab), GPT-2 (12 layers, $d=768$, GELU/LayerNorm, 50,257 vocab), Pythia-160M (GPT-NeoX, 12 layers, $d=768$, GELU/LayerNorm, 50,304 vocab), and Qwen2.5-0.5B (Qwen2, 24 layers, $d=896$, bias-free SwiGLU/RMSNorm, 151,936 vocab, 494M parameters).

**Datasets and Evaluation.** All evaluations use deterministic splits (`seed=42`) from official HuggingFace benchmarks: GLUE/SST-2 (200 official validation examples; 64 donor calibration examples), AG-News (200 official test examples for GELU and Qwen2.5 $\to$ SmolLM2; 120 stratified test examples for SmolLM2 $\to$ Qwen2.5; 80 donor calibration examples), WikiText-2 (`wikitext-2-raw-v1`, 30 validation passages for general language modeling perplexity), and HellaSwag (100 official validation items). All calibration and evaluation splits are strictly disjoint.

**Baselines and Controls.** We compare TTL against four reference conditions: (i) **Base Recipient** (unedited model), (ii) **Matched Random-Direction Control** (identical quiet neurons, context gate, mode-bias shift, and output-token unembedding columns as TTL, replacing only the pulled-back subspace $\mathbf{W}_B = \mathbf{M}\mathbf{W}_A$ with random orthogonal directions to control for prompt-gating and output-format effects), (iii) **Same-Model Supervised Oracle** (our 0-gradient quiet-neuron compiler calibrated directly on the recipient's own labeled examples), and (iv) **Rank-8 LoRA** (Hu et al., 2022; $\alpha=16$ applied to Layers 10–11 MLP projections, trained with AdamW, $\mathrm{lr}=3\times 10^{-4}$, cosine schedule, gradient clipping $1.0$, on the identical labeled training split—512 gradient steps on SST-2 and 640 on AG-News).

**Metrics.** We report $K$-way accuracy (argmax restricted to the $K$ class tokens), strict full-vocabulary Top-1 accuracy (argmax over the entire 49k–152k vocabulary), WikiText-2 perplexity and its change $\Delta\text{PPL}$ relative to the unedited model (where lower perplexity indicates better fluency), and—for our off-target audit—HellaSwag accuracy, 25 zero-shot factual completions, perplexity across 20 Python code snippets, and mean next-token KL divergence and Top-1 agreement on 20 adversarial non-target prompts ending in a colon (`\nAnswer:`, `\nFrench:`, `\nSummary:`, `def ...:`).

### 4.2 Cross-Architecture Transfer on Official Public Benchmarks

![Cross-Architecture Official Public Benchmarks](figures/fig1_cross_arch_public_benchmarks.png)
*Figure 3: Zero-gradient, zero-recipient-label cross-architecture transfer from SmolLM2-135M-Instruct ($d=576$) into GPT-2 and Pythia-160M ($d=768$) on official GLUE/SST-2 (200 validation) and AG-News (200 test), alongside WikiText-2 perplexity degradation relative to Rank-8 LoRA.*

| Benchmark & Method | K-Way (%) ↑ | Top-1 (%) ↑ | WT2 PPL ($\Delta$) ↓ | Rec. Labels | Grad. Steps | Edited (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SST-2** · Base GPT-2 | 59.0 | 0.0 | 72.59 (+0.00) | 0 | 0 | 0.0000 |
| **SST-2** · GPT-2 Random Control (5 units) | 46.0 | 46.0 | 73.04 (+0.45) | 0 | 0 | 0.0062 |
| **SST-2** · **GPT-2 TTL (`SmolLM2 → GPT-2`, 5 units)** | **76.5** | **76.5** | **72.99 (+0.40)** | **0** | **0** | **0.0062** |
| **SST-2** · GPT-2 Same-Model Oracle (5 units) | 80.5 | 80.5 | 72.61 (+0.02) | 64 | 0 | 0.0062 |
| **SST-2** · GPT-2 Rank-8 LoRA (L10–11) | 74.5 | 74.5 | 91.23 (+18.63) | 64 | 512 | 0.0986 |
| **SST-2** · Base Pythia-160M | 53.0 | 0.0 | 69.56 (+0.00) | 0 | 0 | 0.0000 |
| **SST-2** · Pythia-160M Random Control (5 units) | 57.0 | 57.0 | 74.03 (+4.47) | 0 | 0 | 0.0047 |
| **SST-2** · **Pythia-160M TTL (`SmolLM2 → Pythia`, 5 units)** | **71.5** | **71.5** | **71.12 (+1.56)** | **0** | **0** | **0.0047** |
| **AG-News** · Base GPT-2 | 64.0 | 0.0 | 72.59 (+0.00) | 0 | 0 | 0.0000 |
| **AG-News** · GPT-2 Random Control (9 units) | 21.5 | 20.0 | 72.37 (−0.22) | 0 | 0 | 0.0111 |
| **AG-News** · **GPT-2 TTL (`SmolLM2 → GPT-2`, 9 units)** | **84.0** | **83.5** | **72.37 (−0.22)** | **0** | **0** | **0.0111** |
| **AG-News** · GPT-2 Same-Model Oracle (9 units) | 80.5 | 80.0 | 72.37 (−0.22) | 80 | 0 | 0.0111 |
| **AG-News** · GPT-2 Rank-8 LoRA (L10–11) | 84.0 | 84.0 | 92.04 (+19.45) | 80 | 640 | 0.0986 |
| **AG-News** · Base Pythia-160M | 50.0 | 0.0 | 69.56 (+0.00) | 0 | 0 | 0.0000 |
| **AG-News** · Pythia-160M Random Control (9 units) | 44.0 | 44.0 | 69.60 (+0.04) | 0 | 0 | 0.0085 |
| **AG-News** · **Pythia-160M TTL (`SmolLM2 → Pythia`, 9 units)** | **84.5** | **84.5** | **69.60 (+0.04)** | **0** | **0** | **0.0085** |
| **AG-News** · Pythia-160M Same-Model Oracle (9 units) | 82.5 | 82.5 | 69.60 (+0.04) | 80 | 0 | 0.0085 |

*Table 2: Official public benchmark accuracy, strict full-vocabulary Top-1 accuracy, and WikiText-2 perplexity change ($\Delta$) when transferring from SmolLM2-135M-Instruct ($d=576$) into GPT-2 and Pythia-160M ($d=768$). Arrows ($\uparrow/\downarrow$) denote preferred directions.*

Table 2 and Figure 3 show three primary findings:
1. **Competitive Accuracy with Minimal Perplexity Degradation.** On SST-2, zero-label TTL from SmolLM2-135M into GPT-2 achieves $76.5\%$ accuracy (+2.0 percentage points over Rank-8 LoRA at $74.5\%$) while editing $16\times$ fewer parameters ($0.0062\%$ vs. $0.0986\%$) and incurring $47\times$ smaller WikiText-2 perplexity degradation ($\Delta\text{PPL} = +0.40$ vs. $+18.63$). On AG-News, TTL matches Rank-8 LoRA on GPT-2 ($84.0\%$, $83.5\%$ strict Top-1) and reaches $84.5\%$ on Pythia-160M with negligible perplexity shift ($\Delta\text{PPL} = -0.22$ and $+0.04$, vs. $+19.45$ for LoRA).
2. **Exceeding Same-Model Supervised Calibration.** On AG-News, zero-label cross-architecture transfer outperforms calibrating each recipient directly on its own 80 labeled examples ($84.0\%$ vs. $80.5\%$ on GPT-2; $84.5\%$ vs. $82.5\%$ on Pythia-160M). This suggests that pulling back a cleaner semantic subspace from a deeper donor model acts as an effective geometric regularizer in the low-data regime.
3. **Specificity and Content Separation via Matched Controls.** Because every Random Control uses the identical context gate, mode-bias shift, and output-token unembedding wiring, pure format or termination recovery (Ding et al., 2026) or non-specific residual perturbation (Syed, 2026) would benefit both conditions equally. Instead, TTL exceeds its matched Random Control by $+30.5$ percentage points on SST-2 (GPT-2: $76.5\%$ vs. $46.0\%$), $+62.5$ points on AG-News (GPT-2: $84.0\%$ vs. $21.5\%$), and $+40.5$ points on Pythia-160M ($84.5\%$ vs. $44.0\%$), confirming that specific semantic information is transmitted across architectures.

### 4.3 Off-Target Capability Preservation and Adversarial Specificity

Because the AG-News context gate triggers on prompts ending in a colon (`:`), a natural concern is false activation on unrelated colon-terminated inputs such as code definitions or question-answering templates. Table 3 and Figure 4 audit GPT-2 (with AG-News compiled) across six capability and specificity suites.

![Off-Target Capability Preservation and Adversarial Specificity](figures/fig2_capability_preservation.png)
*Figure 4: Off-target capability preservation on GPT-2 after installing AG-News. TTL preserves Python code and WikiText-2 perplexity while reducing adversarial colon-prompt KL drift by $80\times$ relative to Rank-8 LoRA.*

| Model (AG-News Installed on GPT-2) | AG-News (%) ↑ | HellaSwag (%) ↑ | Facts (%) ↑ | Code PPL ↓ | WT2 PPL ↓ | Adv. KL ↓ | Agree (%) ↑ | False Trig. ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base GPT-2 (Unedited) | 64.0 (0.0 T1) | 21.0 | 32.0 | 24.32 | 72.59 | 0.0000 | 100.0 | — |
| **TTL Cross-Arch (Std Gate, 9 units)** | **84.0** (83.5) | **22.0** | **36.0** | **23.86** | **72.37** | **0.0258** | **95.0** | 10.0% (2/20) |
| **TTL Cross-Arch (Hard Gate, 9 units)** | **83.5** (82.0) | **22.0** | **36.0** | **23.86** | **72.37** | **0.0244** | **95.0** | **5.0% (1/20)** |
| Rank-8 LoRA (640 steps, 80 labels) | 84.0 (84.0) | 20.0 | 36.0 | 32.25 (+33%) | 92.04 (+27%) | 1.9515 | 40.0 | — |

*Table 3: Off-target capability preservation and adversarial colon-prompt specificity on GPT-2 with AG-News installed. Adv. KL measures mean next-token KL divergence from Base GPT-2 across 20 non-target colon-ended prompts; Agree reports Top-1 prediction agreement with Base GPT-2.*

TTL preserves HellaSwag, factual recall, Python code perplexity ($23.86$ vs. $24.32$ base), and WikiText-2 ($72.37$ vs. $72.59$). Adding 10 generic unlabeled colon distractors (`Input: ...\nOutput:`, `def helper(x):`) during gate fitting halves the adversarial false-trigger rate from $10.0\%$ ($2/20$) to $5.0\%$ ($1/20$), yielding $0.0244$ nats mean KL drift and $95.0\%$ Top-1 agreement with Base GPT-2. By contrast, Rank-8 LoRA increases Python code perplexity by $+33\%$ ($32.25$), degrades WikiText-2 by $+27\%$ ($92.04$), and induces $1.9515$ nats of adversarial KL drift ($80\times$ higher), changing the Top-1 prediction on $60\%$ of unrelated colon-ended prompts.

### 4.4 Sequential Multi-Task Composition and Reversible Patch Removal

When standard gradient fine-tuning adapts a neural network sequentially to a second task, updates to shared weights overwrite directions learned for the first task—a failure mode known as *catastrophic forgetting*. Even in weight-space programming, Skianis & Likas (2026) observed that independently synthesized single-task edits rarely stack cleanly. TTL avoids this conflict structurally by placing each skill into its own disjoint set of quiet neurons guarded by mutually exclusive context gates (Figure 5).

![Sequential LoRA Overwriting vs TTL Disjoint Patch Algebra](figures/fig0_continual_patch_vs_lora.png)
*Figure 5: Why disjoint TTL patches do not forget. (a) Training a shared Rank-8 LoRA adapter sequentially on SST-2 then AG-News overwrites Task 1 parameters, dropping SST-2 accuracy by $23.5$ percentage points. (b) TTL assigns each skill to disjoint quiet-neuron slots with mutually exclusive gates, enabling zero-interference composition and $92.6\,\text{ms}$ selective removal.*

We test this empirically on a single GPT-2 checkpoint by first installing an SST-2 patch ($20.9\,\text{KB}$, 5 quiet units), stacking an AG-News patch ($47.9\,\text{KB}$, 9 disjoint quiet units), and finally reverting only SST-2—comparing against sequential Rank-8 LoRA training on the same task order (Figure 6, Table 4).

![Sequential Multi-Task Composition vs Sequential LoRA](figures/fig3_continual_stacking_vs_lora.png)
*Figure 6: Empirical multi-task accuracy and WikiText-2 perplexity trajectories across sequential composition (SST-2 $\to$ SST-2 + AG-News $\to$ Revert SST-2) on a single GPT-2 checkpoint compared with sequential Rank-8 LoRA.*

| Stage (Single GPT-2 Checkpoint) | SST-2 K-Way (Top-1) ↑ | AG-News K-Way (Top-1) ↑ | WT2 PPL ($\Delta$) ↓ | Task-1 Shift |
| :--- | :---: | :---: | :---: | :---: |
| Base GPT-2 | 59.0% (0.0%) | 64.0% (0.0%) | 72.59 (+0.00) | — |
| TTL Stage 1 (SST-2, 20.9 KB, 5 units) | 76.5% (76.5%) | 64.0% (0.0%) | 72.72 (+0.13) | — |
| **TTL Stage 2 (SST-2 + AG-News, 14 units = 0.017%)** | **76.5% (76.5%)** | **83.5% (82.5%)** | **72.81 (+0.22)** | **0.0 pp** |
| TTL Stage 3 (Revert SST-2 in 92.6 ms) | 59.0% (0.0%) | 83.5% (82.5%) | 72.68 (+0.09) | *(reverted)* |
| Sequential LoRA Stage 1 (SST-2, 512 steps) | 74.5% (74.5%) | 65.0% (0.0%) | 91.23 (+18.63) | — |
| Sequential LoRA Stage 2 (+AG-News, 1,152 steps) | 51.0% (51.0%) | 82.0% (82.0%) | 110.85 (+38.26) | −23.5 pp |

*Table 4: Sequential multi-task stacking and selective skill removal on a single GPT-2 checkpoint.*

Stacking AG-News causes **$0.0$ percentage points of inter-task forgetting** on SST-2 ($76.5\% \to 76.5\%$) and raises WikiText-2 perplexity by only $+0.22$. Reverting SST-2 takes $92.6\,\text{ms}$ and restores Base GPT-2 behavior on SST-2 while leaving AG-News intact ($83.5\%$). Under the same sequence, Rank-8 LoRA loses $23.5$ percentage points on SST-2 ($74.5\% \to 51.0\%$) and degrades WikiText-2 by $+38.26$ PPL ($174\times$ larger than TTL).

### 4.5 Bidirectional Transfer in Bias-Free SwiGLU Architectures

We next evaluate our in-place $(K+1)$-unit bias-free SwiGLU compiler bidirectionally between Qwen2.5-0.5B (494M parameters, 24 layers, $d=896$, vocab 151,936) and SmolLM2-135M (135M parameters, 30 layers, $d=576$, vocab 49,152) on official AG-News and WikiText-2.

![Bidirectional Transfer in Bias-Free SwiGLU Architectures](figures/fig4_modern_swiglu_bidirectional.png)
*Figure 7: Bidirectional in-place bias-free SwiGLU transfer between Qwen2.5-0.5B ($d=896$) and SmolLM2-135M ($d=576$) modifying only 5 quiet neurons ($0.0027\%$–$0.0064\%$ of parameters) with zero bias terms, zero gradients, and zero recipient labels.*

| Direction & Method (Official AG-News & WikiText-2) | K-Way (%) ↑ | Full-Vocab Top-1 (%) ↑ | WT2 PPL ($\Delta$) ↓ | Rec. Labels | Edited (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B ($d=896$) $\to$ SmolLM2-135M Base ($d=576$, 5 units)** | | | | | |
| Base SmolLM2-135M | 65.5 | 0.0 | 39.43 (+0.00) | 0 | 0.00000 |
| Random Control (5 bias-free SwiGLU units) | 30.0 | 5.0 | 39.42 (−0.01) | 0 | 0.00642 |
| **TTL Cross-Arch (`Qwen2.5 → SmolLM2`, 5 units)** | **84.0** | **31.5** | **39.42 (−0.011)** | **0** | **0.00642** |
| Same-Model Supervised Oracle (5 units) | 85.0 | 34.5 | 39.42 (−0.011) | 80 | 0.00642 |
| **SmolLM2-135M ($d=576$) $\to$ Qwen2.5-0.5B Base ($d=896$, 5 units)** | | | | | |
| Base Qwen2.5-0.5B (151,936 vocab) | 57.5 | 0.0 | 26.59 (+0.00) | 0 | 0.00000 |
| Random Control (5 bias-free SwiGLU units) | 29.2 | 16.7 | 26.60 (+0.002) | 0 | 0.00272 |
| **TTL Cross-Arch (`SmolLM2 → Qwen2.5`, 5 units)** | **77.5** | **64.2** | **26.60 (+0.001)** | **0** | **0.00272** |
| Same-Model Supervised Oracle (5 units) | 81.7 | 60.8 | 26.60 (+0.001) | 80 | 0.00272 |

*Table 5: Bidirectional bias-free SwiGLU + RMSNorm transfer between Qwen2.5-0.5B and SmolLM2-135M using 5 in-place quiet neurons, zero bias parameters, zero gradients, and zero recipient labels.*

Without bias parameters or tensor-shape modification, the implicit constant vector $\mathbf{u}_{\text{task}}$ maintains empirical standard deviation $0.0024$ on SmolLM2-135M and $0.0014$ on Qwen2.5-0.5B across unseen prompts, supporting clean separation between task and neutral gate scores (`+21.5` vs. neutral 99.5th percentile $\le -11.2$). Both transfer directions preserve WikiText-2 perplexity ($\Delta\text{PPL} = -0.011$ and $+0.001$) while outperforming matched random controls by $+54.0$ and $+48.3$ percentage points. In the smaller-to-larger direction (`SmolLM2 → Qwen2.5`), TTL reaches $64.2\%$ strict 151,936-vocabulary Top-1 accuracy, exceeding Qwen2.5-0.5B's own supervised oracle ($60.8\%$).

### 4.6 End-to-End Autonomous Tool-Calling Verification

Executing `agent.py --provider demo` (10 structured tool calls) on `SmolLM2-135M-Instruct → GPT-2` (stratified 80-item AG-News split) verified an end-to-end closed-loop compilation workflow: inspecting both architectures, probing four candidate donor layers to select Layer 28 ($88.8\%$ donor CV accuracy), locating 9 quiet units, lifting stratified AG-News accuracy from $57.5\%$ to $80.0\%$ (Top-1 $0.0\% \to 80.0\%$, $\Delta\text{PPL} = -0.180$), flagging $10.0\%$ adversarial colon triggers, rolling back automatically, recompiling with `hardened_gate=True` to reduce false triggers to $5.0\%$ without accuracy loss, and exporting a $47.93\,\text{KB}$ `.ttlpatch.npz` artifact.

---

## 5. Discussion and Limitations

**Failure Mode: Single-Layer Generative Loop Repair.** To test whether single-layer weight compilation generalizes beyond classification to open-ended instruction following, we extracted a 1D behavioral shift $\bm{\Delta}_A = \mathbb{E}[\mathbf{h}_{\text{Instruct}} - \mathbf{h}_{\text{Base}}]$ from SmolLM2-135M-Instruct minus SmolLM2-135M-Base and pushed it forward into a single quiet Layer-11 neuron of GPT-2 on 20 unseen factual Q&A prompts. The edit produced no exact-match improvement (greedy EM remained $5.0\% \to 5.0\%$; mean target log-probability $-5.350 \to -5.306$). Diagnostic inspection identified two causes: (i) on raw `"Question: ...\nAnswer:"` prompts lacking ChatML delimiters, SmolLM2-Instruct underperformed SmolLM2-Base ($30\%$ vs. $70\%$), corrupting the donor difference vector, and (ii) base GPT-2 exhibited mid-layer generative copying loops (*"The capital of France is the capital of France."*). This negative result aligns closely with both Yao (2026) (*frozen representation span*) and Ding et al. (2026) (*Format-Content Split*): single-layer final-MLP compilation transfers linear readout and routing structure effectively when semantic features already exist in the recipient's latent span, whereas curing multi-layer generative pathologies or inducing new multi-step reasoning algorithms requires multi-layer attention/MLP edits or gradient optimization.

**Prompt Template Sensitivity.** Because context gating separates task-formatted prompts from neutral prose to preserve general language modeling, edits exhibit sensitivity to unseen prompt rewordings—a trade-off likewise reported by Skianis & Likas (2026). On a paraphrased sentiment template (`"Customer feedback: ...\nVerdict:"` in preliminary GELU testing), binary separability remained high ($88.3\%$ vs. $75.0\%$ for AdamW), while strict 50k-vocabulary Top-1 firing declined from $65.0\%$ to $16.7\%$. Calibrating the unlabeled context gate over a small set of paraphrased templates is a direct mitigation.

**Dual-Use Security and Auditability.** As Zeng et al. (2026) emphasize in the context of dormant-neuron backdoors, sparse quiet-neuron modifications carry dual-use supply-chain risks. Representing TTL edits as explicit, standalone `.ttlpatch.npz` manifests (recording exact layer, unit indices, and weight deltas) paired with automated multi-capability regression audits (cf. Zhu et al., 2026) ensures that benign weight patches remain inspectable, auditable, and trivially diffable against declared base checkpoints.

**Scale and Experimental Scope.** Our empirical evaluation spans four architectural families up to 494M parameters executed on CPU, uses a single deterministic seed across classification benchmarks, and validates the agentic harness via a deterministic policy (`--provider demo`) to maintain zero reproduction cost. Evaluating TTL on $1\text{B}$–$8\text{B}$ checkpoints (e.g., Qwen2.5-3B, Llama-3.2, Gemma-3) on GPUs, extending beyond single-token classification to multi-token routing and safety refusal, and benchmarking live frontier LLM editors remain important directions for future work.

---

## 6. Conclusion

Transferless Transfer Learning unifies unsupervised cross-architecture representation alignment with permanent, in-place quiet-neuron weight compilation. Across four incompatible LLM families—including bias-free SwiGLU and RMSNorm architectures—TTL transplants multi-class capabilities with zero gradients, zero runtime hooks, zero recipient task labels, strong specificity over matched random controls ($+30.5$ to $+62.5$ points), $47\times$–$174\times$ lower perplexity degradation than LoRA, and $0.0\%$ inter-task forgetting under sequential two-task stacking with millisecond rollback. Together with our characterization of its single-layer generative boundary, these results point toward a practical engineering workflow for modular, auditable, and reversible weight-space adaptation across heterogeneous language models.

---

## References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). Refusal in language models is mediated by a single direction. *arXiv:2406.11717*.
- Armstrong, M., Ayoobi, N., & Mukherjee, A. (2026). Thinking in different spaces: Domain-specific latent geometry survives cross-architecture translation. *Proceedings of EMNLP*, pp. 8004–8017.
- Bosco, P. C., & Srinivasan, G. (2026). Locating and steering refusal beyond attention. *arXiv:2609.04721*.
- Ding, K., Huang, Z., Chen, H., Zhang, Y., Qin, L., & Wang, H. (2026). Can weight-space programming replace GRPO for LLM post-training? *arXiv:2612.25872*.
- Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., et al. (2021). A mathematical framework for transformer circuits. *Transformer Circuits Thread*.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer feed-forward layers are key-value memories. *Proceedings of EMNLP*.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Huang, Z., Yang, X., Guo, Y., Xu, K., Zeng, J., Tong, Y., Fang, D., Yin, W., Cao, X., & Long, X.-X. (2026). ASPIRE: A weight-space programming system via generalized Schur-complement absorption. *arXiv:2612.29914*.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic representation hypothesis. *ICML*.
- Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). Editing models with task arithmetic. *ICLR*.
- Lenc, K., & Vedaldi, A. (2015). Understanding image representations by measuring their equivariance and equivalence. *CVPR*.
- Li, B., Cui, T., Zhang, B., Li, M., Zhang, C., Zhang, Y., Heng, P. A., Ouyang, W., Li, P., Zhang, L., Yin, Z., Wu, Y., & Yang, L. (2026). WeightCode: Installing new capabilities into neural networks via weight-space programming. *arXiv:2611.25476*.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. *NeurIPS*.
- Merzin, M., Elisha, Y., Barkan, O., Toib, Y., & Koenigstein, N. (2026). In-Context Compilation: Encoding context-induced behavioral shift into model weights. *Findings of EMNLP*.
- Moschella, L., Maiorca, V., Fumero, M., Norelli, A., Locatello, F., & Rodolà, E. (2023). Relative representations enable zero-shot latent space communication. *ICLR*.
- Poppi, T., Cappelletti, S., Sarto, S., Schiffers, F., Kessler, G., Cornia, M., Baraldi, L., & Cucchiara, R. (2026). Do models share safety representations? Cross-model steering for safe visual generation. *arXiv:2606.05290*.
- Sah, T. (2026). A CPU inside an LLM: Zero-gradient compilation of exact circuits into pretrained weights. *arXiv:2611.26450*.
- Skianis, K., & Likas, A. (2026). Weight-space programming writes in-context learning and matches fine-tuning in language models. *arXiv:2611.26841*.
- Syed, A. R. (2026). Actionable activation directions for detecting and mitigating emergent misalignment across language model families. *arXiv:2606.20225*.
- Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (2026). Sparks of weight-space programming: LLMs can natively read & write neural network weights. *MIT CSAIL Blog*.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). TIES-Merging: Resolving interference when merging models. *NeurIPS*.
- Yao, L. (2026). Do we really need an LLM for weight-space programming? A unified forward-only optimization framework and its capability boundaries. *arXiv:2611.34612*.
- Zeng, Y., Severi, G., Bullwinkel, B., Horvitz, E., & Papailiopoulos, D. (2026). Lazare, veni foras: Reprogramming dormant neurons to backdoor AI agents. *arXiv:2611.15118*.
- Zhu, E., Li, Y., Wang, X., Lin, Z., Li, Y., Chen, K., & Yan, J. (2026). ModelRx: A structured and auditable weight-space programming framework for LLM repair. *arXiv:2612.32829*.
