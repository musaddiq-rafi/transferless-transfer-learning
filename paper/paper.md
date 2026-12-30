<!-- Generated from main.tex by build_markdown.py. Do not edit. -->

# Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space

Abdullah Al Musaddiq, S. M. Mahbub Uddin Ahmed · December 2026

## Abstract

Adapting a pretrained language model usually requires gradient training on labeled examples, and reusing weights across models requires a shared architecture. We ask whether a classification skill can instead be written directly into the weights of a model with a different architecture, without gradients or recipient task labels. **Transferless Transfer Learning (TTL)** is a closed-form procedure that (i) fits a linear map between donor and recipient hidden states on unlabeled text, (ii) translates a linear classifier fitted on the donor into the recipient’s coordinates, (iii) selects last-layer MLP units that are nearly silent on neutral prose, and (iv) overwrites them with a gated circuit that opens on task prompts. We evaluate four model families ($124\text{M}$ to $7.6\text{B}$ parameters) on five benchmarks with $2$ to $14$ classes, editing $0.0015\%$ to $0.036\%$ of recipient weights. TTL beats matched random-direction controls by $14.5$ to $79.3$ percentage points. Topic classification transfers well: $85.5\%$ on AG-News and $85.9\%$ on DBPedia-14 in GPT-2, and $88.0\%$–$88.8\%$ and $89.4\%$–$92.9\%$ in $1.4\text{B}$–$1.7\text{B}$ recipients. Sentiment and emotion results are largely explained by removing recipient label bias. Aligning on prompts the donor classifier never saw changes AG-News accuracy by at most $1.2$ points but costs about $2$ points on DBPedia-14 in small recipients. On GPT-2 AG-News, TTL matches tuned, KL-regularized rank-8 LoRA ($85.5\%$) with no perplexity increase and more than $3\times$ lower drift on $20$ unrelated prompts. Four skills fit in one GPT-2 checkpoint with at most $0.2$ points of forgetting. We also report two failures: the gate is sensitive to prompt rewording, and last-layer edits do not repair free-form generation.

<div class="center">

**Code and results:** <https://github.com/musaddiq-rafi/transferless-transfer-learning>

</div>

## 1. Introduction

Teaching a pretrained language model a new task normally means training it. Full fine-tuning, low-rank adaptation (LoRA; Hu et al., 2022), and distillation all compute gradients on examples of the task. Methods that avoid training by combining existing weights, such as task arithmetic (Ilharco et al., 2023) and TIES-Merging (Yadav et al., 2023), require all models to share the same architecture. A skill learned by one model therefore cannot be reused directly in a model of a different family.

Two recent lines of work each remove one of these constraints. *Weight-space programming* shows that weights can be edited without gradients: Takehi et al. (2026) report that a frontier language model reduced looping in Qwen3.5-0.8B by changing $0.016\%$ of its weights, and later work replaces the language-model editor with closed-form procedures (Zeng et al., 2026; Merzin et al., 2026; Yao, 2026). These methods edit one model using information from that same model. *Cross-architecture alignment* shows that the hidden states of different models are often related by a linear map (Huh et al., 2024; Armstrong et al., 2026; Bosco & Srinivasan, 2026). These methods change activations while the model runs, and leave its weights untouched.

This paper combines the two ideas and asks: *can a classification skill be translated from one language model to another of a different architecture, and stored permanently in the weights of the recipient, without gradients and without giving the recipient any task labels?*

There are two obstacles. First, the models use different coordinate systems. SmolLM2-135M represents a token with $576$ numbers and GPT-2 with $768$, and even models of equal width arrange similar concepts along different directions. Second, most neurons serve many purposes at once, so overwriting arbitrary neurons damages unrelated abilities.

TTL addresses the first obstacle with a linear map fitted on text that both models read, and the second by writing only to units that are almost silent on ordinary text (Figure 1). A gate keeps the new units silent unless the input looks like a task prompt.

![image](figures/fig0_ttl_overview.png)

**Figure 1.** Overview of TTL. (1) Donor $A$ and recipient $B$ read the same unlabeled text, and ridge regression fits a map $\mathbf{M}$ between their hidden states. (2) The map translates a donor classifier $\mathbf{W}_A$ into the recipient’s coordinates. (3) The last-layer MLP units with the smallest output on neutral prose are selected. (4) The translated classifier is written into those units behind a gate that opens only for task prompts. The bars in step 3 are illustrative.

Because an edit can raise accuracy for reasons unrelated to the transferred skill, we pay particular attention to controls. Syed (2026) found that directions mapped across architectures did no better than random ones, and Ding et al. (2026) found that many weight-space edits fix the format of an answer and not its content. We therefore compare against random directions installed in the same circuit, against a baseline that only removes the recipient’s label bias, against a version in which alignment and donor-training prompts do not overlap, against exact runtime activation hooks, and against tuned and neutral-KL-regularized LoRA.

Our contributions are as follows.

1.  We introduce a gradient-free procedure that translates a linear classifier between language models of different architectures, selects the donor layer automatically without recipient labels, and stores the skill permanently in $5$ to $29$ quiet MLP units (Section 3).

2.  We derive two circuits: a $(2K+1)$-unit differential GELU circuit and a bias-free $(K+1)$-unit SwiGLU circuit with distractor-suppressed Top-1 calibration that leaves all tensor shapes unchanged (Section 3.3).

3.  Across nine models from $124\text{M}$ to $7.6\text{B}$ parameters and five benchmarks ($K=2$ to $K=14$), we find a consistent empirical split: topical and question-type tasks (AG-News, DBPedia-14, TREC-6) transfer above label-bias removal and random controls, reaching $88.0\%$–$88.8\%$ on AG-News and $89.4\%$–$92.9\%$ on DBPedia-14 at $1.4\text{B}$–$7.6\text{B}$ scale, whereas affective tasks (SST-2, Emotion-6) are weaker and largely explained by label-bias removal (Sections 4.2–4.7).

4.  We compare against tuned and neutral-KL-regularized LoRA, measure the trade-off between gate specificity and prompt paraphrase invariance, stack four skills simultaneously in one model ($40$ units, $\le 0.2$ pp forgetting) with selective removal, and report a negative result on free-form generation (Sections 4.4–5).

## 2. Related Work

##### Editing the weights of a single model.

Several methods write new behavior into a few MLP units without training. Zeng et al. (2026) reprogram fewer than ten dormant units in the final SwiGLU block to insert a backdoor. Zhu et al. (2026) compile repairs into $2$ to $13$ gated units and test each repair for regressions. Huang et al. (2026) free redundant units via generalized Schur-complement absorption so that new rules can be written into them. Skianis & Likas (2026) study what language-model editors write when asked to install a task. They find that the editors most often write the in-context-learning task vector into near-silent MLP units keyed to the prompt format, usually leaving perplexity untouched but losing accuracy when prompt wording changes. Merzin et al. (2026) write the effect of a prompt into attention output projections, and Yao (2026) gives a general closed-form framework together with its limits. Sah (2026) compiles exact arithmetic circuits by widening the network. All of these methods edit one model using information from that model. WeightCode (Li et al., 2026) moves an executable editing *program* across independently trained vision transformers by running it again on each target. TTL instead translates a learned classifier from one language model to another of a different architecture.

##### Aligning representations across models.

Independently trained networks often learn representations that are related by simple transformations (Lenc & Vedaldi, 2015; Moschella et al., 2023; Huh et al., 2024). Recent work uses this property to steer one model with directions taken from another. Armstrong et al. (2026) replace the hidden states of a student with mapped teacher states and find almost no correlation ($r \approx -0.07$) between alignment quality and behavioral correction. Poppi et al. (2026) transfer safety directions to visual generators, and Bosco & Srinivasan (2026) transfer refusal directions between transformers and state-space models. Syed (2026) transfers misalignment directions between four model families, but reports that random directions work comparably well. These methods act on activations at inference time, whereas TTL writes the mapped directions into the weights. Our random-direction and runtime-hook controls directly address both concerns.

##### Mechanistic basis and model merging.

TTL relies on the view of MLP layers as key-value memories (Geva et al., 2021) and of the residual stream as a shared channel between layers (Elhage et al., 2021). It is related to closed-form factual editing (Meng et al., 2022) and to the finding that a single direction can mediate a behavior (Arditi et al., 2024). Table 1 summarizes how TTL differs from the approaches above.

| Approach                                                                                                                                                          | No gradients | No runtime hooks | Same shape | Across architectures | No recipient labels | Stack and remove |
|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------:|:----------------:|:----------:|:--------------------:|:-------------------:|:----------------:|
| LoRA (Hu et al., 2022)                                                                                                                                            |      ✗       |        ✓         |     ✓      |          ✗           |          ✗          |     Partial      |
| Weight merging (Ilharco et al., 2023; Yadav et al., 2023)                                                                                                         |      ✓       |        ✓         |     ✓      |          ✗           |          ✗          |     Partial      |
| Cross-model steering (Armstrong et al., 2026; Poppi et al., 2026; Syed, 2026; Bosco & Srinivasan, 2026)                                                           |      ✓       |        ✗         |     ✓      |          ✓           |       Partial       |        ✗         |
| Single-model weight editing (Takehi et al., 2026; Zeng et al., 2026; Skianis & Likas, 2026; Merzin et al., 2026; Yao, 2026; Huang et al., 2026; Zhu et al., 2026) |   Partial    |        ✓         |     ✓      |          ✗           |       Partial       |     Partial      |
| Exact circuit grafting (Sah, 2026)                                                                                                                                |      ✓       |        ✓         |     ✗      |          ✗           |          ✓          |     Partial      |
| WeightCode (Li et al., 2026)                                                                                                                                      |      ✓       |        ✓         |     ✓      |       Partial        |          ✗          |     Partial      |
| TTL (ours)                                                                                                                                                        |      ✓       |        ✓         |     ✓      |          ✓           |          ✓          |        ✓         |

**Table 1.** Comparison of TTL with related approaches. “Same shape” means that no tensor changes size. “Partial” marks properties that hold only for some methods or settings in a row: single-model weight editing includes optional local gradient refinement (Zeng et al., 2026); WeightCode (Li et al., 2026) reruns programs across independently trained Vision Transformers and demonstrates sequential stacking without explicit selective removal.

## 3. Method

### 3.1 Problem Setting

We are given two pretrained language models: a *donor* $A$ with hidden width $d_A$ and a *recipient* $B$ with hidden width $d_B$. They may differ in width, depth, normalization, activation function, and tokenizer. The task has $K$ classes, and each class corresponds to one output token $t_1, \dots, t_K$ in the vocabulary of $B$.

TTL uses three sets of text: a small labeled calibration set, whose labels are used only on the donor; unlabeled task-formatted prompts $\mathcal{X}_{\text{task}}$; and neutral prose $\mathcal{X}_{\text{neu}}$ from WikiText-2. All computation uses forward passes and closed-form linear algebra. As a safeguard, our implementation freezes all parameters and makes `Tensor.backward` raise an error.

### 3.2 Aligning the Models and Translating the Classifier

Both models read the same $N$ unlabeled texts, consisting of prose and task-formatted prompts. For each text we record the input to the MLP at the final token, after normalization. This gives $\mathbf{H}_A^{(\ell)} \in \mathbb{R}^{N \times d_A}$ at donor layer $\ell$ and $\mathbf{H}_B \in \mathbb{R}^{N \times d_B}$ at the last recipient layer. We subtract the column means and divide by the root-mean-square norms $\sigma_A$ and $\sigma_B$ to obtain $\tilde{\mathbf{H}}_A$ and $\tilde{\mathbf{H}}_B$. Ridge regression in its dual form then gives the map $$\mathbf{M}_\lambda = \tilde{\mathbf{H}}_B^\top \left( \tilde{\mathbf{H}}_B \tilde{\mathbf{H}}_B^\top + \lambda \mathbf{I}_N \right)^{-1} \tilde{\mathbf{H}}_A \in \mathbb{R}^{d_B \times d_A}, \qquad \mathbf{M} = \frac{\sigma_A}{\sigma_B} \mathbf{M}_\lambda.$$

On the donor alone, we fit a $K$-class ridge classifier $\mathbf{W}_A \in \mathbb{R}^{d_A \times K}$ to the labeled calibration set. Multiplying by $\mathbf{M}$ expresses its class directions in the coordinates of the recipient: $$\mathbf{W}_B = \mathrm{col\text{-}norm}(\mathbf{M}\mathbf{W}_A) \in \mathbb{R}^{d_B \times K}.$$ Because the ridge solution is linear in its targets, $\mathbf{M}\mathbf{W}_A$ equals, up to a scalar, the ridge regression of the donor’s class scores $\mathbf{H}_A\mathbf{W}_A$ on the recipient states with the same $\lambda$. TTL can therefore be read as closed-form distillation of a linear readout, whose result is then stored in the recipient’s weights. Computing $\mathbf{M}$ explicitly allows one alignment to serve several classifiers.

For each class direction $\mathbf{w}_{B,c}$, a threshold $\tau_c$ and a scale $s_c$ are set to the mean and standard deviation of $\mathbf{X}_{\text{task},B}\,\mathbf{w}_{B,c}$ over the unlabeled task prompts.

##### Zero-label donor layer selection.

We choose $\lambda \in \{1, 5, 15, 50, 150, 500\}$ by five-fold cross-validated $R^2$ on the unlabeled texts. Section 4.3 shows that choosing the donor layer $\ell$ by global alignment $R^2$ across all $d_A$ coordinates can select earlier layers whose task subspace is weaker. We therefore score each candidate donor layer $\ell$ using only donor labels and unlabeled recipient prompts via $$\mathrm{Score}(\ell) = \mathrm{Acc}_{\text{CV}}^{(A)}(\ell) \cdot \frac{1}{K}\sum_{c=1}^{K}\cos\!\Big(\mathrm{ctr}(\mathbf{H}_{A,\text{task}}^{(\ell)}\mathbf{w}_{A,c}),\;\mathrm{ctr}(\mathbf{H}_{B,\text{task}}\mathbf{M}^{(\ell)}\mathbf{w}_{A,c})\Big),$$ which weights donor 5-fold cross-validation accuracy by how closely $\mathbf{M}^{(\ell)}$ preserves centered $K$-class task projections. For comparability with our initial GPT-2 and Pythia-160M runs we keep donor layer $27$ there and validate $\mathrm{Score}(\ell)$ across SwiGLU and extended benchmarks.

##### Possible label leakage.

Unless stated otherwise, the task prompts used to fit $\mathbf{M}$ are the ones on which the donor classifier was trained. The recipient never receives labels, but the donor classifier fits its own training prompts almost perfectly, so $\mathbf{M}\mathbf{W}_A$ could carry label information about them. Sections 4.3, 4.5, and 4.6 repeat transfers with completely disjoint unlabeled prompts to measure this effect.

### 3.3 Writing the Classifier into Quiet Units

Each unit in an MLP layer can be read as a key-value pair (Geva et al., 2021): its input weights decide when it fires, and its output weights decide what it adds to the residual stream. Some units are almost silent on ordinary text and can be overwritten at little cost. We rank the units $j$ of the last recipient layer by their expected output norm on neutral prose, $$\mathrm{Impact}(j) = \mathbb{E}_{t \sim \mathcal{X}_{\text{neu}}}\big[|h_j(t)|\big]\, \|\mathbf{w}_{\text{out},j}\|_2,$$ and overwrite only the lowest-ranked ones.

The new units must stay silent on ordinary text and produce a *signed* score for each class on task prompts. Both circuits below combine a gate $C(\mathbf{x})$, which detects task prompts, with class scores $S_c(\mathbf{x}) = (\mathbf{w}_{B,c}^\top \mathbf{x} - \tau_c)/s_c$ (Figure 2).

![image](figures/fig0_quiet_neuron_mechanism.png)

**Figure 2.** How the circuits combine a gate with a signed class score. (a) On neutral text the gate score is strongly negative, so GELU and SiLU are close to zero. (b) A pair of GELU units outputs approximately $2S_c$ when the gate is open ($C=5$) and nothing when it is closed ($C=-5.5$). (c) A single SwiGLU unit multiplies the two quantities directly (open: $C=5$; closed: $C=-9.5$). All curves are computed from the unit equations.

##### GELU circuit ($2K+1$ units).

GPT-2 and Pythia-160M use $\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{out}}\,\mathrm{GELU}(\mathbf{W}_{\text{in}}\mathbf{x} + \mathbf{b})$. We fit the gate $C(\mathbf{x}) = \beta_{\text{ctx}}(\mathbf{w}_{\text{ctx}}^\top \mathbf{x} - \tau_{\text{ctx}})$ by ridge regression to separate task prompts from neutral prose, and scale it so that $C(\mathbf{x}) \le -5.5$ on every neutral calibration token, where $\mathrm{GELU}(-5.5) \approx -10^{-7}$. The class directions are made orthogonal to $\mathbf{w}_{\text{ctx}}$. A GELU unit cannot output large negative values, so each class uses two units with opposite signs: $$z_{c\pm}(\mathbf{x}) = C(\mathbf{x}) \pm S_c(\mathbf{x}), \quad \mathbf{v}_{c\pm} = \pm a_{\text{cls}}\mathbf{v}_{\text{cls},c} \implies \mathrm{GELU}(C + S_c) - \mathrm{GELU}(C - S_c) \approx 2 S_c(\mathbf{x}).$$ The approximation holds when the gate is open ($C \gg 2$), and the gate value cancels within each pair. The output direction $\mathbf{v}_{\text{cls},c} \propto \mathrm{zero\text{-}mean}(\boldsymbol{\gamma} \odot (\mathbf{W}_{\text{lm}}[t_c] - \bar{\mathbf{W}}_{\text{lm}}))$ raises the logit of class token $t_c$, where $\boldsymbol{\gamma}$ is the scale of the final LayerNorm. One further unit, the *mode unit*, raises all $K$ class tokens together and subtracts the mean class logits of the recipient on the unlabeled prompts.

##### SwiGLU circuit ($K+1$ units) and Top-1 calibration.

SmolLM2 and Qwen2.5 use bias-free SwiGLU layers, $\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{down}}\big(\mathrm{SiLU}(\mathbf{W}_{\text{gate}}\mathbf{x}) \odot \mathbf{W}_{\text{up}}\mathbf{x}\big)$. The product already separates a gate from a signed value, so one unit per class is enough. Zeng et al. (2026) give both branches the same direction to emit a fixed token; we give them different directions so that the output follows the class score.

Without biases, the threshold $\tau_c$ must be expressed as a linear function of the input. We solve $(\mathbf{X}_{\text{task}}^\top \mathbf{X}_{\text{task}} + \lambda \mathbf{I})\,\mathbf{u}_{\text{task}} = \mathbf{X}_{\text{task}}^\top \boldsymbol{1}$ for a vector $\mathbf{u}_{\text{task}}$ whose product with any task prompt is close to one (standard deviation $0.0014$ to $0.0024$). The gate $\mathbf{w}_{\text{gate}}$ comes from weighted ridge regression without centering, scaled so $\mathbf{w}_{\text{gate}}^\top \mathbf{x} \le -9.5$ at the $99.5$th percentile of neutral tokens ($\mathrm{SiLU}(-9.5) \approx -7\times 10^{-4}$). Unit $j_c$ for class $c$ is $$\mathbf{W}_{\text{gate}}[j_c] = \beta_{\text{gate}}\mathbf{w}_{\text{gate}}, \qquad \mathbf{W}_{\text{up}}[j_c] = \frac{\mathbf{w}_{B,c} - \tau_c \mathbf{u}_{\text{task}}}{s_c \cdot \overline{\mathrm{SiLU}(C)}}, \qquad \mathbf{W}_{\text{down}}[:, j_c] = R_{\text{cls}}\,\mathbf{v}_{\text{cls},c},$$ and the mode unit uses $\mathbf{W}_{\text{up}}[j_0] \propto \mathbf{u}_{\text{task}}$. Adding an update of norm $R$ increases the denominator of the final RMSNorm, which we invert analytically using the pre-norm root mean square $\mathrm{rms}_h$: $$\label{eq:rms}
    R = \frac{a \cdot \mathrm{rms}_h}{\sqrt{\max(0.25,\; 1 - a^2 / d_B)}}, \qquad a = \frac{\Delta_{\text{target}}}{\mathrm{gain}}.$$ In our initial SwiGLU runs, naive $\mathbf{v}_{\text{mode}}$ also overlapped with high-prior non-class tokens, lowering full-vocabulary Top-1 accuracy relative to $K$-way accuracy. To fix this without recipient labels, we suppress distractors by identifying the top-$8$ non-class tokens on unlabeled task prompts, subtracting their mean unembedding direction ($0.65\,\mathbf{v}_{\text{comp}}$) from $\mathbf{v}_{\text{mode}}$, re-orthogonalizing against $\{\mathbf{v}_{\text{cls},c}\}$, selecting $R_{\text{mode}} \in [1.5\,\mathrm{rms}_h, 14\,\mathrm{rms}_h]$ by bounded 1D search on unlabeled residuals, and rescaling $R_{\text{cls}}$ using the post-mode RMS $\sqrt{\mathrm{rms}_h^2 + R_{\text{mode}}^2/d_B}$.

##### Patches.

The result is stored as a *patch*: a file of $21$ to $48$ KB listing the layer, unit indices, and weights. Patches for different tasks occupy disjoint units; removing a patch reloads the base checkpoint and applies the remaining patches.

### 3.4 Worked Example

Suppose the AG-News classifier has been written into nine units of GPT-2. For `def add(a, b):`, the gate score is strongly negative, all nine units output almost zero, and GPT-2 continues the code as before. For `Headline: NASA launches a new Mars rover. Category:`, the gate opens, the unit pairs score the hidden state along the four translated class directions, and the highest score raises the logit of `Sci/Tech`. Both cases are ordinary forward passes of the edited model.

## 4. Experiments

### 4.1 Setup

##### Models and data.

We evaluate four model families: SmolLM2-135M (Llama architecture, $30$L, $d=576$, SwiGLU/RMSNorm), GPT-2 ($12$L, $d=768$, GELU/LayerNorm), Pythia-160M (GPT-NeoX, $12$L, $d=768$, GELU/LayerNorm), and Qwen2.5-0.5B ($24$L, $d=896$, bias-free SwiGLU/RMSNorm). To evaluate scaling beyond $0.5\text{B}$ parameters, we test five larger checkpoints on dual Tesla T4 GPUs: Pythia-1.4B ($24$L, $d=2048$, GELU/LayerNorm), Qwen2.5-1.5B ($28$L, $d=1536$), SmolLM2-1.7B ($24$L, $d=2048$), Qwen2.5-3B ($36$L, $d=2048$), and Qwen2.5-7B ($28$L, $d=3584$). We test five official HuggingFace benchmarks: SST-2 ($K=2$), AG-News ($K=4$), TREC-6 ($K=6$ question types), Emotion-6 ($K=6$ affective states), and DBPedia-14 ($K=14$ ontology topics). Perplexity is measured on $30$ validation passages of WikiText-2. Calibration and test splits never overlap.

##### Baselines and controls.

We compare TTL against six alternatives: (i) *Base* (unedited recipient), (ii) *Base, label bias removed* (subtracting mean unlabeled class logits with no weight edit), (iii) *Random control* (identical units, gate, mode unit, and output directions, with $\mathbf{W}_B$ replaced by random Gaussian unit vectors), (iv) *Runtime activation hook* (applying the exact translated linear update $\mathbf{W}_B$ at runtime without quiet-neuron folding), (v) *Same-model oracle* (TTL calibrated on recipient labels), and (vi) *Rank-8 LoRA* ($\alpha=16$ on GPT-2 layers $10$–$11$), evaluated across an 8-configuration sweep covering MLP and attention targets, learning rates ($10^{-4}, 3\times 10^{-4}$), epochs ($3, 5, 8$), and *Neutral-KL LoRA* regularized with $\lambda_{\text{KL}}\mathrm{KL}(p_{\text{base}}\,\|\,p_\theta)$ on the same $16$ WikiText-2 passages used by TTL.

##### Metrics.

*$K$-way accuracy* picks the class token with the highest logit. *Top-1 accuracy* requires the correct class token to be the most likely token across the full vocabulary ($49\text{k}$–$152\text{k}$ tokens).

### 4.2 Initial Single-Draw Comparison on SST-2 and AG-News

![image](figures/fig1_cross_arch_public_benchmarks.png)

**Figure 3.** Single-draw transfer from SmolLM2-135M-Instruct to GPT-2 and Pythia-160M ($200$ test examples). Error bars are $95\%$ binomial intervals and dotted lines mark chance. (c) WikiText-2 perplexity change vs. untuned rank-8 LoRA; Section 4.4 presents the full tuned and KL-regularized LoRA Pareto frontier.

| Method                 | $K$-way (%) | Top-1 (%) | $\Delta$PPL | Labels | Gradient steps | Weights edited (%) |
|:-----------------------|------------:|----------:|------------:|-------:|---------------:|-------------------:|
| *SST-2, GPT-2*         |             |           |             |        |                |                    |
| Base                   |        59.0 |       0.0 |           – |      0 |              0 |                  0 |
| Random control         |        46.0 |      46.0 |       +0.45 |      0 |              0 |             0.0062 |
| TTL                    |        76.5 |      76.5 |       +0.40 |      0 |              0 |             0.0062 |
| Same-model oracle      |    **80.5** |      80.5 |       +0.02 |     64 |              0 |             0.0062 |
| LoRA (untuned)         |        74.5 |      74.5 |      +18.63 |     64 |            512 |             0.0986 |
| *SST-2, Pythia-160M*   |             |           |             |        |                |                    |
| Base                   |        53.0 |       0.0 |           – |      0 |              0 |                  0 |
| Random control         |        57.0 |      57.0 |       +4.47 |      0 |              0 |             0.0047 |
| TTL                    |        71.5 |      71.5 |       +1.56 |      0 |              0 |             0.0047 |
| Same-model oracle      |    **73.0** |      73.0 |       +2.00 |     64 |              0 |             0.0047 |
| *AG-News, GPT-2*       |             |           |             |        |                |                    |
| Base                   |        64.0 |       0.0 |           – |      0 |              0 |                  0 |
| Random control         |        21.5 |      20.0 |       −0.22 |      0 |              0 |             0.0111 |
| TTL                    |    **84.0** |      83.5 |       −0.22 |      0 |              0 |             0.0111 |
| Same-model oracle      |        80.5 |      80.0 |       −0.22 |     80 |              0 |             0.0111 |
| LoRA (untuned)         |    **84.0** |      84.0 |      +19.45 |     80 |            640 |             0.0986 |
| *AG-News, Pythia-160M* |             |           |             |        |                |                    |
| Base                   |        50.0 |       0.0 |           – |      0 |              0 |                  0 |
| Random control         |        44.0 |      44.0 |       +0.04 |      0 |              0 |             0.0085 |
| TTL                    |    **84.5** |      84.5 |       +0.04 |      0 |              0 |             0.0085 |
| Same-model oracle      |        82.5 |      82.5 |       +0.04 |     80 |              0 |             0.0085 |

**Table 2.** Single-draw transfer from SmolLM2-135M-Instruct to GPT-2 and Pythia-160M ($200$ test examples). $\Delta$PPL is the change in WikiText-2 perplexity from the base model ($72.59$ for GPT-2, $69.56$ for Pythia-160M). “Labels” counts labeled examples given to the recipient.

Figure 3 and Table 2 summarize the initial single-draw ($n=200$) transfers from SmolLM2-135M-Instruct. TTL beats the random control in all four settings (by $30.5$ and $62.5$ points on GPT-2, and by $14.5$ and $40.5$ points on Pythia-160M) and stays within $4$ points of the same-model oracle. Because a single $200$-example draw has a standard error of about $3$ points, we next turn to multi-draw evaluations on larger test sets.

### 4.3 Multi-Draw Robustness, Label Leakage, and Label-Bias Controls

![image](figures/fig5_robustness.png)

**Figure 4.** Accuracy over eight disjoint calibration draws on larger test sets ($800$ examples for SST-2, $1000$ for AG-News). Each dot is one draw, vertical ticks are means, and dotted lines mark chance.

| Method                               |  SST-2, GPT-2  | SST-2, Pythia-160M | AG-News, GPT-2 | AG-News, Pythia-160M |
|:-------------------------------------|:--------------:|:------------------:|:--------------:|:--------------------:|
| Base                                 |      59.9      |        52.9        |      67.6      |         53.6         |
| Base, label bias removed (no edit)   | 70.1 $\pm$ 1.7 |   69.6 $\pm$ 1.1   | 69.4 $\pm$ 0.6 |    60.3 $\pm$ 0.3    |
| Random control                       | 45.3 $\pm$ 5.5 |   52.3 $\pm$ 4.4   | 26.5 $\pm$ 7.6 |    24.4 $\pm$ 8.0    |
| Runtime activation hook (no folding) | 75.5 $\pm$ 3.6 |   69.3 $\pm$ 3.9   | 86.1 $\pm$ 0.5 |    85.3 $\pm$ 0.8    |
| TTL (weight-folded, no hooks)        | 75.6 $\pm$ 3.7 |   69.2 $\pm$ 4.4   | 85.5 $\pm$ 0.7 |    85.1 $\pm$ 0.8    |
| TTL, disjoint prompts                | 73.0 $\pm$ 4.5 |   67.5 $\pm$ 4.2   | 85.5 $\pm$ 0.7 |    85.4 $\pm$ 1.0    |
| TTL, prose only                      | 63.5 $\pm$ 4.1 |   59.5 $\pm$ 3.4   | 82.6 $\pm$ 1.1 |    82.3 $\pm$ 0.9    |
| Same-model oracle                    | 76.0 $\pm$ 1.7 |   68.1 $\pm$ 2.4   | 84.2 $\pm$ 1.8 |    82.3 $\pm$ 2.7    |
| Donor classifier (in donor)          | 74.7 $\pm$ 3.8 |   74.7 $\pm$ 3.8   | 84.9 $\pm$ 1.0 |    84.9 $\pm$ 1.0    |

**Table 3.** $K$-way accuracy (%) over eight calibration draws (mean $\pm$ sd) on $800$ SST-2 and $1000$ AG-News test examples, including exact runtime activation hooks (no weight folding) and donor probe accuracy.

Figure 4 and Table 3 repeat transfers to GPT-2 and Pythia-160M across eight disjoint calibration draws on $800$ SST-2 and $1000$ AG-News test examples. Four results stand out.

##### No evidence of label leakage on AG-News.

Using separate unlabeled prompts for alignment (*disjoint prompts*) leaves AG-News accuracy unchanged ($85.5\%$ on GPT-2, $85.4\%$ on Pythia-160M), matching the donor classifier itself ($84.9\%$). Removing task prompts altogether (*prose only*) still reaches $82.6\%$ and $82.3\%$ on AG-News but drops sharply on SST-2 ($63.5\%$ and $59.5\%$).

##### Label bias explains SST-2 on Pythia, but not AG-News.

Subtracting mean unlabeled class logits without any weight edit reaches $70.1\%$ (GPT-2) and $69.6\%$ (Pythia-160M) on SST-2, explaining much of GPT-2’s gain and all of Pythia’s. On AG-News it reaches only $69.4\%$ and $60.3\%$, which is $16.1$ and $24.8$ percentage points below TTL.

##### Weight folding matches runtime activation hooks.

Applying the same translated linear update $\mathbf{W}_B = \mathbf{M}\mathbf{W}_A$ via inference-time activation hooks (no GELU approximation, no quiet-neuron overwrite) yields $75.5\%$ / $69.3\%$ on SST-2 and $86.1\%$ / $85.3\%$ on AG-News. In $K$-way accuracy, permanent weight folding stays within $0.55$ percentage points across these four settings ($+0.16, -0.03, -0.55, -0.15$ pp) without needing runtime hooks (Figure 5c). The full-vocabulary Top-1 gap is larger on GPT-2 AG-News ($84.1\%$ folded vs. $85.9\%$ with hooks, $-1.84$ pp). We did not run hooks on the other tasks or models.

##### Donor layer sensitivity.

Global alignment $R^2$ would select donor layer $20$ in all four settings instead of layer $27$, lowering accuracy every time ($64.5\%$ vs. $76.5\%$ on GPT-2 SST-2; $82.0\%$ vs. $84.5\%$ on Pythia AG-News). Using $\mathrm{Score}(\ell)$ from Equation (3) instead selects late layers ($27$–$28$ on SmolLM2, $21$ on Qwen2.5; Section 4.5).

### 4.4 Tuned and Neutral-KL LoRA Pareto Frontier

![image](figures/fig6_pareto_and_hooks.png)

**Figure 5.** Fair baseline comparison on GPT-2 AG-News ($n=1000$, $3$ draws) and runtime-hook fidelity ($8$ draws). (a, b) Pareto curves for tuned MLP LoRA, attention LoRA, and neutral-KL LoRA given the same $16$ WikiText-2 passages as TTL. (c) Weight-folded TTL matches exact runtime activation hooks within $0.55$ pp in $K$-way accuracy.

| Method                                          |       AG-N Acc (%) | AG-N $\Delta$PPL |   AG-N KL | AG-N Agree (%) |      SST-2 Acc (%) | SST-2 $\Delta$PPL |  SST-2 KL | SST-2 Agree (%) |
|:------------------------------------------------|-------------------:|-----------------:|----------:|---------------:|-------------------:|------------------:|----------:|----------------:|
| LoRA MLP ($\mathrm{lr}=10^{-4}$, 3 ep)          |     73.3 $\pm$ 0.2 |            +0.80 |     0.030 |           85.0 |     68.9 $\pm$ 3.7 |             +0.09 |     0.028 |            90.0 |
| LoRA MLP ($\mathrm{lr}=10^{-4}$, 8 ep)          |     82.2 $\pm$ 0.5 |            +2.06 |     0.110 |           80.0 |     73.8 $\pm$ 3.6 |             +0.72 |     0.120 |            80.0 |
| LoRA Attn ($\mathrm{lr}=3\times 10^{-4}$, 5 ep) |     83.2 $\pm$ 0.4 |            +2.56 |     0.189 |           70.0 |     74.1 $\pm$ 2.0 |             +1.02 |     0.211 |            61.7 |
| LoRA MLP ($\mathrm{lr}=3\times 10^{-4}$, 3 ep)  |     82.9 $\pm$ 0.6 |            +2.46 |     0.151 |           78.3 |     66.0 $\pm$ 8.6 |             +1.34 |     0.212 |            80.0 |
| LoRA MLP ($\mathrm{lr}=3\times 10^{-4}$, 5 ep)  |     84.8 $\pm$ 0.9 |            +3.05 |     0.227 |           73.3 |     74.5 $\pm$ 4.9 |             +2.34 |     0.388 |            78.3 |
| LoRA MLP ($\mathrm{lr}=3\times 10^{-4}$, 8 ep)  | **85.8** $\pm$ 0.6 |            +3.65 |     0.306 |           70.0 |     74.6 $\pm$ 5.2 |             +4.46 |     0.720 |            58.3 |
| LoRA + Neutral KL (5 ep, $\lambda=1$)           |     84.6 $\pm$ 0.7 |            +1.46 |     0.134 |           80.0 |     72.8 $\pm$ 2.1 |             +1.33 |     0.263 |            78.3 |
| LoRA + Neutral KL (8 ep, $\lambda=2$)           |     85.5 $\pm$ 0.8 |            +0.49 |     0.086 |           78.3 |     74.0 $\pm$ 4.1 |             +1.21 |     0.330 |            76.7 |
| TTL, standard gate (0 grad, 0 labels)           |     85.5 $\pm$ 0.7 |        **−0.22** |     0.022 |           96.3 |     75.6 $\pm$ 3.7 |             +0.23 |     0.670 |            83.8 |
| TTL, hardened gate (0 grad, 0 labels)$^\dagger$ |     85.5 $\pm$ 0.7 |        **−0.22** | **0.020** |       **98.1** | **75.7** $\pm$ 3.7 |         **−0.20** | **0.011** |       **100.0** |

**Table 4.** Tuned and neutral-KL rank-8 LoRA Pareto sweep on GPT-2 ($3$ calibration draws, $n=1000$ AG-News, $n=800$ SST-2) vs. zero-gradient, zero-label TTL. Neutral-KL LoRA receives the same $16$ WikiText-2 passages as TTL. LoRA values are means over three draws. All TTL values are means over the eight draws of Table 3. $^\dagger$The hardened gate also sees ten unlabeled colon-ended prompts, disjoint from the $20$ test prompts, that LoRA did not receive (`hardened_gate_check.py`).

The large LoRA perplexity spike in Table 2 ($+19.45$) came from untuned training with no retention penalty. For a fairer comparison, Figure 5 and Table 4 evaluate tuned MLP LoRA, attention LoRA, and *Neutral-KL LoRA* regularized on the same $16$ WikiText-2 passages used by TTL (using frozen-prefix caching through layers $0$–$9$, verified to match full forward passes within $10^{-4}$ logit difference). Tuning and KL regularization help LoRA considerably, cutting AG-News $\Delta$PPL to $+0.49$ at $85.5\%$ accuracy. Even against this regularized baseline, TTL matches AG-News accuracy ($85.5\%$) with no perplexity increase ($-0.22$ vs. $+0.49$), $3.9\times$ lower adversarial colon-prompt KL drift ($0.022$ vs. $0.086$; $3.4\times$ on the first three draws), and higher Top-1 agreement ($96.3\%$ vs. $78.3\%$), while editing $9\times$ to $16\times$ fewer parameters without gradients or target labels. The most accurate LoRA run ($3\times 10^{-4}$, 8 epochs) reaches $85.8\%$, but raises perplexity by $3.65$ and KL to $0.306$.

On SST-2 the picture depends on the gate. TTL accuracy ($75.6\%$) is within one standard deviation of the LoRA runs near $74\%$, but the standard gate also opens on some unrelated colon-ended prompts. Its KL averages $0.670$ and varies widely across draws ($0.04$ to $1.44$), higher than all but one LoRA run ($0.028$–$0.720$), with $83.8\%$ agreement. A *hardened* gate, fitted with ten additional unlabeled colon-ended prompts as negatives, reduces the KL to $0.011$ with $100\%$ agreement and $\Delta$PPL $=-0.20$ at unchanged accuracy ($75.7\%$, eight draws). LoRA did not receive these ten prompts, so this row shows what the gate can achieve and is not a matched comparison.

##### Computational cost.

Table 5 compares end-to-end wall-clock time and peak resident memory in isolated child processes on the same 4-core CPU for GPT-2 AG-News. Solving the donor probe ($0.02$ s) and five-fold cross-validated alignment map $\mathbf{M}$ ($0.31$ s) takes $0.34$ s combined, and scanning neutral passages plus compiling the nine-unit circuit takes $7.5$ s. Including unbatched recipient forward passes, TTL finishes in $49.3$ s when donor states are loaded from disk and in $114.4$ s when they are computed fresh, compared to $109.4$ s for standard 5-epoch LoRA and $223.6$ s for 8-epoch Neutral-KL LoRA ($640$ gradient steps, penalty every fourth step as in Table 4). TTL is therefore faster than LoRA mainly when donor states are reused. Both LoRA runs use full forward passes; caching the frozen layers would make them faster. TTL does not save memory: its peak is $1811$ MB with cached donor states and $2380$ MB without, against $1210$–$1436$ MB for LoRA. TTL edits $8.9\times$ fewer parameters ($13{,}833$ vs. $122{,}880$) and writes an $8.7\times$ smaller patch ($55.3$ KB raw / $47.9$ KB compressed vs. $481.9$ KB). On the $1.4\text{B}$–$7.6\text{B}$ dual-T4 runs (Section 4.7), TTL requires only inference-time memory (no optimizer states or backward activation graphs), with measured peaks of $16.1$ GB across both GPUs for Qwen2.5-7B forward extraction, $5.7$ GB for SmolLM2-1.7B extraction, and $3.6$–$3.9$ GB for writing and evaluating the SmolLM2-1.7B edit.

| Metric                         |            TTL (ours) | Tuned LoRA (5 ep) | Neutral-KL LoRA (8 ep) |
|:-------------------------------|----------------------:|------------------:|-----------------------:|
| Training steps                 |                     0 |               400 |                    640 |
| Gradient computation           |                    No |               Yes |                    Yes |
| Runtime hooks                  |                    No |                No |                     No |
| Recipient task labels          |                     0 |                80 |                     80 |
| Alignment + probe solve (s)    |                  0.34 |                 – |                      – |
| Quiet-unit scan + compile (s)  |                   7.5 |                 – |                      – |
| Wall time (s)                  | 49.3 (114.4 w/ donor) |             109.4 |                  223.6 |
| Peak CPU RSS (MB)              |  1811 (2380 w/ donor) |              1210 |                   1436 |
| Edited parameters (% of GPT-2) |       13,833 (0.011%) |  122,880 (0.099%) |       122,880 (0.099%) |
| Saved artifact size (KB)       |     55.3 (47.9 comp.) |             481.9 |                  481.9 |

**Table 5.** Isolated computational cost on GPT-2 AG-News (4-core CPU, identical $80$-example calibration set and $16$ WikiText-2 neutral passages; `benchmark_cost.py`). The Neutral-KL column applies the penalty every fourth step, as in Table 4; applying it at every step takes $368.4$ s.

### 4.5 Eight-Draw Bidirectional SwiGLU Transfer and Top-1 Calibration

![image](figures/fig4_modern_swiglu_bidirectional.png)

**Figure 6.** Eight-draw bidirectional AG-News transfer between bias-free SwiGLU models (5 units, $0.0027\%$–$0.0064\%$ weights). Hatched bars show strict full-vocabulary Top-1 accuracy ($49\text{k}$ on SmolLM2, $152\text{k}$ on Qwen2.5).

| Method                                                                |        $K$-way (%) |           Top-1 (%) | $\Delta$PPL | Labels | Weights edited (%) |
|:----------------------------------------------------------------------|-------------------:|--------------------:|------------:|-------:|-------------------:|
| *Qwen2.5-0.5B ($L21$) $\to$ SmolLM2-135M ($n=600$, 8 draws)*          |                    |                     |             |        |                    |
| Base                                                                  |     63.0 $\pm$ 0.0 |       0.0 $\pm$ 0.0 |           – |      0 |                  0 |
| Base, label bias removed                                              |     64.4 $\pm$ 0.7 |       0.0 $\pm$ 0.0 |           – |      0 |                  0 |
| Random control                                                        |     29.1 $\pm$ 8.6 |     25.3 $\pm$ 11.4 |      −0.011 |      0 |             0.0064 |
| TTL (original scaling)                                                | **84.7** $\pm$ 1.2 |      45.7 $\pm$ 3.8 |      −0.011 |      0 |             0.0064 |
| TTL (distractor-suppressed Top-1)                                     |     78.7 $\pm$ 3.6 | **71.9** $\pm$ 17.0 |      −0.011 |      0 |             0.0064 |
| TTL, disjoint prompts (calibrated)                                    |     77.5 $\pm$ 3.5 |     71.1 $\pm$ 15.5 |      −0.011 |      0 |             0.0064 |
| Same-model oracle (calibrated)                                        |     77.7 $\pm$ 3.5 |     71.0 $\pm$ 16.0 |      −0.011 |     80 |             0.0064 |
| Donor classifier (in Qwen2.5)                                         |     82.4 $\pm$ 2.7 |      82.4 $\pm$ 2.7 |           – |     80 |                  – |
| *SmolLM2-135M-Instruct ($L28$) $\to$ Qwen2.5-0.5B ($n=400$, 8 draws)* |                    |                     |             |        |                    |
| Base                                                                  |     59.2 $\pm$ 0.0 |       0.0 $\pm$ 0.0 |           – |      0 |                  0 |
| Base, label bias removed                                              |     70.2 $\pm$ 1.0 |       0.0 $\pm$ 0.0 |           – |      0 |                  0 |
| Random control                                                        |     27.9 $\pm$ 5.4 |      27.4 $\pm$ 5.7 |      −0.001 |      0 |             0.0027 |
| TTL (calibrated Top-1)                                                | **84.4** $\pm$ 1.6 |  **83.9** $\pm$ 1.4 |      −0.001 |      0 |             0.0027 |
| TTL, disjoint prompts                                                 |     83.5 $\pm$ 1.2 |      83.1 $\pm$ 1.1 |      −0.001 |      0 |             0.0027 |
| TTL, prose only                                                       |     74.3 $\pm$ 2.4 |      73.8 $\pm$ 2.6 |      −0.001 |      0 |             0.0027 |
| Same-model oracle                                                     |     81.4 $\pm$ 2.8 |      80.9 $\pm$ 2.6 |      −0.001 |     80 |             0.0027 |
| Donor classifier (in SmolLM2)                                         |     83.2 $\pm$ 1.6 |      83.2 $\pm$ 1.6 |           – |     80 |                  – |

**Table 6.** Eight-draw bidirectional AG-News transfer between SwiGLU models (5 units, mean $\pm$ sd). Donor layers ($L21$ for Qwen2.5, $L28$ for SmolLM2) are selected automatically by zero-label $\mathrm{Score}(\ell)$. $\Delta$PPL is measured on draw 0 ($39.43$ base for SmolLM2, $29.96$ for Qwen2.5).

Figure 6 and Table 6 extend our bias-free SwiGLU evaluation to eight disjoint calibration draws. Zero-label $\mathrm{Score}(\ell)$ automatically selects $L21$ on Qwen2.5 (avoiding global $R^2$’s suboptimal $L16$) and $L28$ on SmolLM2 (avoiding $L20$). On SmolLM2 $\to$ Qwen2.5, distractor-suppressed Top-1 calibration raises strict 151,936-vocabulary Top-1 from $64.2\% \pm 2.3\%$ (original scaling) to $83.9\% \pm 1.4\%$ ($84.4\%$ K-way), beating label-bias removal by $+14.2$ pp, random control by $+56.5$ pp, and both the same-model oracle ($81.4\%$) and donor probe ($83.2\%$), with $\Delta\text{PPL}=-0.001$ and nearly unchanged disjoint-prompt accuracy ($83.5\%$). On Qwen2.5 $\to$ SmolLM2, the original scaling reaches $84.7\% \pm 1.2\%$ $K$-way ($+20.3$ pp above label-bias removal) at $45.7\%$ Top-1, whereas distractor suppression raises mean Top-1 to $71.9\%$ at the cost of $6$ points in $K$-way accuracy ($78.7\%$), which reflects tighter RMSNorm headroom at $d=576$. The large Top-1 spread ($\pm 17.0$) comes from one draw at $30.3\%$; the other seven average $77.8\%$.

### 4.6 Scaling to 6–14 Classes, Anchor Efficiency, and 4-Skill Stacking

![image](figures/fig7_extended_and_stacking.png)

**Figure 7.** Scaling beyond two tasks (SmolLM2 $\to$ GPT-2). (a) Five-draw accuracy on TREC-6 ($K=6$), Emotion-6 ($K=6$), and DBPedia-14 ($K=14$, $29$ units). (b) Anchor sample efficiency on AG-News. (c) Simultaneous 4-skill stacking in one GPT-2 model ($40$ disjoint units, $0.049\%$ weights) followed by selective removal of AG-News and TREC-6.

| Task ($K$, units)    | Recip. | Base | Prior rem. | Random |                TTL | TTL disj. | Oracle | Donor | $\Delta$PPL |
|:---------------------|:-------|-----:|-----------:|-------:|-------------------:|----------:|-------:|------:|------------:|
| TREC-6 (6, 13u)      | GPT-2  | 17.6 |       26.2 |   17.5 | **50.7** $\pm$ 3.8 |      48.3 |   49.0 |  58.0 |       −0.10 |
| TREC-6 (6, 13u)      | Pythia | 23.6 |       29.6 |   15.1 | **52.4** $\pm$ 3.1 |      49.3 |   51.2 |  58.0 |       +0.05 |
| Emotion-6 (6, 13u)   | GPT-2  | 25.8 |   **47.1** |   19.0 |     43.3 $\pm$ 4.4 |      39.7 |   45.8 |  42.3 |       +0.25 |
| Emotion-6 (6, 13u)   | Pythia | 19.2 |       36.1 |   18.6 | **36.9** $\pm$ 3.0 |      34.5 |   37.2 |  42.3 |       +0.79 |
| DBPedia-14 (14, 29u) | GPT-2  | 59.6 |       68.6 |   13.7 | **85.9** $\pm$ 0.6 |      83.8 |   86.8 |  76.5 |       +0.61 |
| DBPedia-14 (14, 29u) | Pythia | 55.1 |       68.2 |   12.4 | **81.7** $\pm$ 1.2 |      79.8 |   83.9 |  76.5 |       +1.51 |

**Table 7.** Five-draw transfer from SmolLM2-135M-Instruct ($L27$) to GPT-2 and Pythia-160M on TREC-6 ($n=500$ official test), Emotion-6 ($n=360$), and DBPedia-14 ($n=700$). TTL Top-1 equals $K$-way in every row.

##### Semantic vs. affective transfer boundary across five benchmarks.

Figure 7a and Table 7 test three further multi-class benchmarks across five disjoint calibration draws. On 14-class DBPedia-14 ($29$ quiet units, $0.0358\%$ of GPT-2 / $0.0275\%$ of Pythia), TTL reaches $85.9\% \pm 0.6\%$ on GPT-2 ($+72.2$ pp over random control, $+17.3$ pp over label-bias removal) and $81.7\% \pm 1.2\%$ on Pythia-160M ($+69.3$ pp over random, $+13.5$ pp over label-bias removal), with strict Top-1 equal to $K$-way. Disjoint alignment prompts lower accuracy by about $2$ points (to $83.8\%$ and $79.8\%$), so part of the standard result may depend on sharing prompts with the donor classifier, although TTL remains well above label-bias removal. On 6-class TREC-6 question classification, TTL reaches $50.7\%$ and $52.4\%$ ($+24.5$ and $+22.8$ pp over label-bias removal, close to the same-model oracle) with $\Delta\text{PPL} \le +0.05$; absolute accuracy remains low, and disjoint prompts give $48.3\%$ and $49.3\%$, a drop comparable to the spread across draws. On Emotion-6, where the donor linear probe itself scores only $42.3\%$, TTL ($43.3\%$ / $36.9\%$) offers little or no gain over removing label bias ($47.1\%$ / $36.1\%$). Together with SST-2 and AG-News, these five tasks show a consistent split: topical and entity subspaces transfer well across architectures, question types transfer partially, and shallow affective readouts are limited by donor linear separability and recipient label bias.

##### Anchor efficiency.

Figure 7b varies the number of WikiText-2 prose anchors $N \in [0, 200]$ for AG-News on GPT-2. Prose-only alignment improves steadily from $55.5\%$ ($N=10$) to $78.0\%$ ($N=200$), whereas combining prose with $80$ unlabeled task prompts already saturates at $84.0\%$ from $N=0$.

##### Four-skill simultaneous stacking.

We install four skills one after another into one GPT-2 model using disjoint units. Each gate is fitted with the unlabeled prompts of the other three tasks as additional negatives, so the full set of skills is known in advance. With these patches (SST-2 with $5$ units, AG-News with $9$, TREC-6 with $13$, and Emotion-6 with $13$, totaling $40$ quiet units or $0.0494\%$ of weights), every earlier skill stays within $0.2$ percentage points of its standalone accuracy ($77.0\%, 84.0\%, 55.2\%, 49.7\%$, $\Delta\text{PPL}=+0.58$; Figure 7c). Removing AG-News and TREC-6 leaves SST-2 ($77.0\%$) and Emotion-6 ($50.0\%$) intact and returns perplexity to $72.44$ ($\Delta\text{PPL}=-0.15$).

### 4.7 Scaling to 1.4B–7.6B Models

![image](figures/fig8_scaling_1b_7b.png)

**Figure 8.** Cross-architecture transfer at $1.4\text{B}$–$7.6\text{B}$ scale across five model pairs on dual T4 GPUs. Error bars show standard deviation across $8$ disjoint draws on AG-News ($n=1000$) and $5$ draws on DBPedia-14 ($n=700$); dotted lines mark chance.

| Donor $\to$ Recipient       | Task (L, u, %w)           | Base | Prior | Rand |                  TTL (T1) | Disj. | Orac. | Donor | $\Delta$PPL |
|:----------------------------|:--------------------------|-----:|------:|-----:|--------------------------:|------:|------:|------:|------------:|
| Smol 1.7B $\to$ Qwen 1.5B   | AG-N (L23, 5u, 0.0015%)   | 75.7 |  78.7 | 32.3 | **88.8** $\pm$ 0.6 (88.1) |  89.0 |  87.5 |  87.8 |      +0.007 |
| Smol 1.7B $\to$ Qwen 1.5B   | DBP14 (L23, 15u, 0.0045%) | 79.9 |  80.8 | 18.9 | **92.9** $\pm$ 0.5 (92.9) |  92.1 |  93.1 |  90.5 |      +0.023 |
| Qwen 1.5B $\to$ Smol 1.7B   | AG-N (L25, 5u, 0.0018%)   | 74.5 |  76.0 | 32.9 | **88.7** $\pm$ 0.8 (88.3) |  88.8 |  88.6 |  86.6 |      −0.002 |
| Qwen 1.5B $\to$ Smol 1.7B   | DBP14 (L22, 15u, 0.0054%) | 75.3 |  76.5 | 14.7 | **89.6** $\pm$ 1.3 (89.6) |  90.0 |  90.3 |  93.2 |      +0.127 |
| Qwen 3B $\to$ Smol 1.7B     | AG-N (L35, 5u, 0.0018%)   | 74.5 |  76.0 | 32.9 | **88.4** $\pm$ 1.0 (88.1) |  88.6 |  88.6 |  87.3 |      −0.002 |
| Qwen 3B $\to$ Smol 1.7B     | DBP14 (L32, 15u, 0.0054%) | 75.3 |  76.5 | 14.7 | **89.7** $\pm$ 1.7 (89.7) |  90.0 |  90.3 |  95.3 |      +0.133 |
| Qwen 7B $\to$ Smol 1.7B     | AG-N (L27, 5u, 0.0018%)   | 74.5 |  76.0 | 32.9 | **88.8** $\pm$ 0.7 (88.5) |  88.7 |  88.6 |  87.6 |      −0.001 |
| Qwen 7B $\to$ Smol 1.7B     | DBP14 (L25, 15u, 0.0054%) | 75.3 |  76.5 | 14.7 | **89.4** $\pm$ 1.6 (89.4) |  89.6 |  90.3 |  94.9 |      +0.135 |
| Qwen 1.5B $\to$ Pythia 1.4B | AG-N (L22, 9u, 0.0026%)   | 58.3 |  63.5 | 31.9 | **88.0** $\pm$ 1.4 (70.9) |  88.3 |  86.7 |  87.1 |      −0.002 |
| Qwen 1.5B $\to$ Pythia 1.4B | DBP14 (L22, 29u, 0.0084%) | 69.4 |  73.8 | 13.2 | **92.5** $\pm$ 0.6 (89.0) |  92.0 |  92.5 |  93.2 |      +1.225 |

**Table 8.** Cross-architecture transfer at $1.4\text{B}$–$7.6\text{B}$ scale on AG-News ($K=4$, $8$ draws, $n=1000$) and DBPedia-14 ($K=14$, $5$ draws, $n=700$). Donor layers are selected automatically by zero-label $\mathrm{Score}(\ell)$. “%w” is the percentage of recipient weights edited; “TTL (T1)” reports $K$-way mean $\pm$ sd and strict full-vocabulary Top-1 accuracy.

Figure 8 and Table 8 test whether TTL scales beyond $0.5\text{B}$ models across five cross-architecture pairs spanning $1.41\text{B}$ to $7.62\text{B}$ parameters ($d=1536$ to $3584$). Four patterns appear.

First, transfer strengthens with scale while touching a smaller share of the network. Editing $5$ quiet SwiGLU units ($0.0015\%$–$0.0018\%$ of weights) on AG-News reaches $88.4\%$–$88.8\%$ $K$-way and $88.1\%$–$88.5\%$ strict full-vocabulary Top-1 accuracy (up from $84.4\%$–$85.5\%$ at $124\text{M}$–$494\text{M}$ scale), with $|\Delta\text{PPL}| \le 0.007$. On 14-class DBPedia-14, editing $15$ SwiGLU units ($0.0045\%$–$0.0054\%$) reaches $92.9\%$ $K$-way and $92.9\%$ strict $151,936$-vocab Top-1 on Qwen2.5-1.5B ($\Delta\text{PPL}=+0.023$), beating label-bias removal by $+12.1$ pp and the random control by $+74.0$ pp.

Second, transfer holds across mismatched activations and normalizations at $1.4\text{B}$ scale. Translating from SwiGLU/RMSNorm Qwen2.5-1.5B ($d=1536$) into GELU/LayerNorm Pythia-1.4B ($d=2048$) reaches $88.0\%$ on AG-News ($+24.5$ pp over label-bias removal, $\Delta\text{PPL}=-0.002$) and $92.5\%$ on DBPedia-14 ($+79.3$ pp over the random control, matching the same-model oracle of $92.5\%$).

Third, disjoint-prompt accuracy matches or exceeds standard TTL in $7$ of $10$ settings (for example, $89.0\%$ vs. $88.8\%$ on SmolLM2-1.7B $\to$ Qwen2.5-1.5B AG-News, and $89.6\%$ vs. $89.4\%$ on Qwen2.5-7B $\to$ SmolLM2-1.7B DBPedia-14), and is at most $0.8$ points lower in the other three, so we find no evidence of label leakage at this scale. Zero-label $\mathrm{Score}(\ell)$ also selects strong late layers in every pair, avoiding earlier global-$R^2$ peaks (such as $L16$ on SmolLM2-1.7B, where global $R^2=0.358$ vs. $0.329$ at $L23$, but donor CV is $82.5\%$ vs. $93.8\%$).

Fourth, holding the recipient fixed at SmolLM2-1.7B ($d=2048$) while scaling the Qwen2.5 donor across $1.54\text{B}$, $3.09\text{B}$, and $7.62\text{B}$ ($d=1536, 2048, 3584$) raises donor DBPedia-14 accuracy ($93.2\% \to 95.3\% / 94.9\%$), while recipient transfer stays near SmolLM2-1.7B’s same-model oracle ($89.6\%, 89.7\%, 89.4\%$ vs. $90.3\%$, and $88.7\%, 88.4\%, 88.8\%$ vs. $88.6\%$ on AG-News). TTL therefore recovers nearly all linear separability available in the recipient’s final layer, and further accuracy gains depend on the recipient representation rather than donor size alone.

### 4.8 Side Effects, Prompt-Paraphrase Trade-Off, and Two-Skill Comparison vs. LoRA

![image](figures/fig2_capability_preservation.png)

**Figure 9.** Side effects of installing AG-News in GPT-2. (a, b) Perplexity on unrelated text. (c, d) Next-token drift on $20$ non-news prompts ending in a colon.

| Model / Gate                  | Canon. T1 (%) | Unseen K-way (%) | Unseen T1 (Col / NoCol) | Code PPL | WT2 PPL | Colon KL | Agree (%) |   FT |
|:------------------------------|--------------:|-----------------:|------------------------:|---------:|--------:|---------:|----------:|-----:|
| Base GPT-2                    |           0.0 |             64.0 |         0.0 (0.0 / 0.0) |    24.32 |   72.59 |        – |         – |    – |
| AG-N: Single-template (hard)  |          82.5 |             59.7 |       17.7 (26.5 / 0.0) |    23.86 |   72.37 |    0.024 |      95.0 | 1/20 |
| AG-N: Multi-template (gate)   |          84.0 |             75.4 |      39.8 (51.8 / 16.0) |        – |   72.37 |    0.120 |      90.0 | 5/20 |
| AG-N: Multi-template (full)   |          84.5 |             74.9 |      40.2 (51.0 / 18.8) |        – |   72.37 |    0.159 |      90.0 | 5/20 |
| AG-N: Untuned LoRA            |          84.0 |                – |                       – |    32.25 |   92.04 |    1.952 |      40.0 |    – |
| SST-2: Single-template (hard) |          77.0 |             65.0 |      54.5 (66.2 / 31.0) |        – |   72.39 |    0.006 |     100.0 | 1/20 |
| SST-2: Multi-template (full)  |          81.0 |             70.3 |      68.8 (70.6 / 65.2) |        – |   77.68 |    1.643 |      80.0 | 4/20 |

**Table 9.** Side effects of installing AG-News in GPT-2 ($20$ adversarial colon-ended prompts from other tasks) and multi-template paraphrase evaluation ($6$ held-out templates $\times 200 = 1200$ evals per task).

##### Off-target audits.

Installing AG-News into GPT-2 leaves Python code perplexity ($23.86$ vs. $24.32$), WikiText-2 perplexity ($72.37$ vs. $72.59$), factual recall ($36.0\%$ vs. $32.0\%$), and $20$ adversarial non-target colon prompts ($0.024$ nats KL, $95\%$ Top-1 agreement, $1/20$ false triggers with the hardened gate) nearly unchanged (Figure 9, Table 9). HellaSwag ($21\%$–$22\%$) is uninformative because base GPT-2 scores below $25\%$ chance.

##### Sensitivity to prompt wording.

A single-template gate is sensitive to prompt rewording: across six held-out AG-News paraphrases ($4$ colon-ended, $2$ non-colon; $1200$ evaluations), strict Top-1 falls from $82.5\%$ to $17.7\%$. Calibrating the gate on six diverse unlabeled templates ($4$ colon, $2$ non-colon, disjoint from evaluation) more than doubles unseen-paraphrase Top-1 ($17.7\% \to 40.2\%$; K-way $59.7\% \to 75.4\%$) with no WikiText-2 perplexity increase ($-0.22$) and $90\%$ adversarial agreement ($0.12$–$0.16$ KL). On SST-2, multi-template calibration doubles unseen non-colon Top-1 ($31.0\% \to 65.2\%$), but because phrases such as *“The tone is”* overlap geometrically with ordinary prose, broadening a single hyperplane increases WikiText-2 perplexity ($+5.09$) and colon KL ($1.64$). Handling broad paraphrases without prose leakage will likely require multi-unit disjunctive gates rather than a single linear separator.

##### Two-skill sequential comparison vs. LoRA and tool interface.

![image](figures/fig3_continual_stacking_vs_lora.png)

**Figure 10.** Sequential two-skill installation (SST-2 $\to$ SST-2 + AG-News $\to$ remove SST-2) in one GPT-2 checkpoint vs. sequential rank-8 LoRA.

Under sequential two-task adaptation (SST-2 then AG-News; Figure 10), TTL retains $76.5\%$ on SST-2 after adding AG-News ($83.5\%$, $\Delta\text{PPL}=+0.22$) and removes SST-2 in $92.6\,\text{ms}$, whereas sequential rank-8 LoRA drops SST-2 from $74.5\%$ to $51.0\%$ and raises perplexity by $+38.26$. We also verified the repository’s tool-calling interface using a fixed 10-call script (no autonomous LLM decision-maker), confirming end-to-end inspection, rollback, gate hardening, and bit-exact `.ttlpatch.npz` export/reload via offline unit tests.

## 5. Discussion and Limitations

Pretrained weights need not be treated solely as gradient-only black boxes. TTL does not bypass learning: both models rely on gradient-based pretraining and the donor fits a closed-form linear classifier on calibration labels. Once foundation models encode linearly separable structure, however, skills can be compiled analytically across architectures like modular patches, without gradients, shared shapes, or recipient labels. Three limitations qualify this result, followed by dual-use security considerations.

##### Linear classification, not general capability transfer.

The current method demonstrates single-token $K$-class classification transfer, not general capability or reasoning transfer. Pushing forward the mean hidden-state difference between SmolLM2-135M-Instruct and SmolLM2-135M-Base into one quiet GPT-2 unit left exact-match accuracy on $20$ unseen factual questions at $5.0\%$ (mean answer log-probability $-5.350 \to -5.306$). Diagnostic checks (Appendix C) showed that raw prompts lacked ChatML delimiters (causing the instruct donor to trail its base model, $30\%$ vs. $70\%$) and that base GPT-2 enters mid-layer copying loops unreachable from a last-layer edit, consistent with the forward-only span boundary of Yao (2026).

##### Dependence on recipient linear separability.

Because TTL maps a linear readout into the recipient’s frozen final-layer representation, it cannot synthesize features that the recipient does not already represent linearly. Two findings make this explicit: (i) on shallow affective tasks (SST-2 and Emotion-6), weak donor probes and strong recipient label priors limit transfer gains over label-bias removal, and (ii) scaling the Qwen2.5 donor across $1.54\text{B}$, $3.09\text{B}$, and $7.62\text{B}$ into fixed SmolLM2-1.7B saturates right at SmolLM2-1.7B’s own same-model oracle ($89.4\%$–$89.7\%$ vs. $90.3\%$ on DBPedia-14). Testing larger $7\text{B}$–$70\text{B}$ recipients (including weak-to-strong transfer) remains an open next step.

##### Sensitivity to prompt formulation.

A single linear context gate trades off off-target specificity against invariance to prompt wording. On unseen AG-News paraphrases, strict Top-1 drops from $82.5\%$ to $17.7\%$ under a single-template gate and recovers to $40.2\%$ under multi-template calibration with no WikiText-2 drift. On SST-2, however, multi-template calibration on prose-like endings such as *“The tone is”* increases WikiText-2 perplexity by $+5.09$ and adversarial colon KL to $1.64$ (Appendix C). Achieving paraphrase invariance without prose leakage will likely require multi-unit disjunctive gates rather than a single linear hyperplane.

##### Dual-use security and stealth editing.

Deliberately compiling conditional behavior into quiet MLP units so that ordinary prose perplexity stays unchanged ($\Delta\text{PPL} \approx 0$) raises a direct security question: can malicious or unauthorized capabilities be installed through the same mechanism without noticeably affecting standard evaluations? Zeng et al. (2026) show that the answer is yes: reprogramming fewer than ten dormant units in the final feed-forward block can implant trigger-activated sleeper backdoors with negligible clean-data degradation. Cross-architecture transfer amplifies this concern slightly by removing the need to gather labeled trigger trajectories on every target model independently once a shared representation map is fitted on benign text. At the same time, Zeng et al. (2026) observe that the structural signature of sparse dormant-unit edits enables reference-free anomaly detectors to flag $91.4\%$ of edited checkpoints at a $9.7\%$ false-positive rate. For benign deployment, representing TTL edits as explicit $21$–$48$ KB patch manifests paired with automated regression gates (Zhu et al., 2026) and structural audits of outlier weight norms in low-activity MLP units makes authorized changes auditable and reversible, though it cannot prevent covert edits to open weights.

## 6. Conclusion

We presented Transferless Transfer Learning (TTL), a closed-form method that translates a linear classifier between language models of different architectures and writes it permanently into $5$ to $29$ quiet MLP units without gradients, recipient task labels, or runtime hooks. Across nine checkpoints spanning $124\text{M}$ to $7.6\text{B}$ parameters and five benchmarks ($K=2$ to $14$), TTL beats matched random-direction controls. On GPT-2 AG-News it matches tuned neutral-KL LoRA with no perplexity increase and more than $3\times$ lower adversarial drift, and on GPT-2 and Pythia-160M it stays within $0.55$ percentage points of runtime activation hooks in $K$-way accuracy. It transfers topic classification at $1.4\text{B}$–$7.6\text{B}$ scale ($88.0\%$–$88.8\%$ on AG-News and $89.4\%$–$92.9\%$ on DBPedia-14 while editing $0.0015\%$–$0.0084\%$ of weights), and stacks up to four tasks with at most $0.2$ percentage points of forgetting. Our controls also mark clear boundaries: TTL targets linear classification rather than free-form generation, saturates at the recipient’s linear-separability ceiling, and faces a specificity-invariance trade-off under single-direction gates. Taken together, these findings show that within a recipient’s linearly separable subspace, pretrained weights can be compiled analytically across architectures as compact, reversible patches rather than solely via gradient descent.

## References

- A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, and N. Nanda. Refusal in language models is mediated by a single direction. *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

- M. Armstrong, N. Ayoobi, and A. Mukherjee. Thinking in different spaces: Domain-specific latent geometry survives cross-architecture translation. *Proc. EMNLP*, pp. 8004–8017, 2026.

- P. C. Bosco and G. Srinivasan. Locating and steering refusal beyond attention. *arXiv:2609.04721*, 2026.

- K. Ding, Z. Huang, H. Chen, Y. Zhang, L. Qin, and H. Wang. Can weight-space programming replace GRPO for LLM post-training? *arXiv:2612.25872*, 2026.

- N. Elhage, N. Nanda, C. Olsson, et al. A mathematical framework for transformer circuits. *Transformer Circuits Thread*, 2021.

- M. Geva, R. Schuster, J. Berant, and O. Levy. Transformer feed-forward layers are key-value memories. *Proc. EMNLP*, pp. 5484–5495, 2021.

- E. J. Hu, Y. Shen, P. Wallis, et al. LoRA: Low-rank adaptation of large language models. *ICLR*, 2022.

- Z. Huang, X. Yang, Y. Guo, K. Xu, J. Zeng, Y. Tong, D. Fang, W. Yin, X. Cao, and X.-X. Long. ASPIRE: A weight-space programming system via generalized Schur-complement absorption. *arXiv:2612.29914*, 2026.

- M. Huh, B. Cheung, T. Wang, and P. Isola. The Platonic representation hypothesis. *ICML*, 2024.

- G. Ilharco, M. T. Ribeiro, M. Wortsman, et al. Editing models with task arithmetic. *ICLR*, 2023.

- K. Lenc and A. Vedaldi. Understanding image representations by measuring their equivariance and equivalence. *CVPR*, 2015.

- B. Li, T. Cui, B. Zhang, M. Li, et al. WeightCode: Installing new capabilities into neural networks via weight-space programming. *arXiv:2611.25476*, 2026.

- K. Meng, D. Bau, A. Andonian, and Y. Belinkov. Locating and editing factual associations in GPT. *NeurIPS*, 2022.

- M. Merzin, Y. Elisha, O. Barkan, Y. Toib, and N. Koenigstein. In-Context Compilation: Encoding context-induced behavioral shift into model weights. *Findings of EMNLP*, pp. 20777–20796, 2026.

- L. Moschella, V. Maiorca, M. Fumero, A. Norelli, F. Locatello, and E. Rodolà. Relative representations enable zero-shot latent space communication. *ICLR*, 2023.

- T. Poppi, S. Cappelletti, S. Sarto, F. Schiffers, G. Kessler, M. Cornia, L. Baraldi, and R. Cucchiara. Do models share safety representations? Cross-model steering for safe visual generation. *arXiv:2606.05290*, 2026.

- T. Sah. A CPU inside an LLM: Zero-gradient compilation of exact circuits into pretrained weights. *arXiv:2611.26450*, 2026.

- K. Skianis and A. Likas. Weight-space programming writes in-context learning and matches fine-tuning in language models. *arXiv:2611.26841*, 2026.

- A. R. Syed. Actionable activation directions for detecting and mitigating emergent misalignment across language model families. *arXiv:2606.20225*, 2026.

- R. Takehi, J. Teoh, A. Zhang, and O. Khattab. Sparks of weight-space programming: LLMs can natively read & write neural network weights. Blog post, November 2, 2026. <https://rikiyat.github.io/blog/weight-space-programming/>

- P. Yadav, D. Tam, L. Choshen, C. Raffel, and M. Bansal. TIES-Merging: Resolving interference when merging models. *NeurIPS*, 2023.

- L. Yao. Do we really need an LLM for weight-space programming? A unified forward-only optimization framework and its capability boundaries. *arXiv:2611.34612*, 2026.

- Y. Zeng, G. Severi, B. Bullwinkel, E. Horvitz, and D. Papailiopoulos. Lazare, veni foras: Reprogramming dormant neurons to backdoor AI agents. *arXiv:2611.15118*, 2026.

- E. Zhu, Y. Li, X. Wang, Z. Lin, Y. Li, K. Chen, and J. Yan. ModelRx: A structured and auditable weight-space programming framework for LLM repair. *arXiv:2612.32829*, 2026.

## Appendix A. Mathematical Derivations

### A.1 Dual Ridge Alignment Map and Scale Normalization

Given $N$ paired unlabeled activations $\mathbf{H}_A \in \mathbb{R}^{N \times d_A}$ (donor) and $\mathbf{H}_B \in \mathbb{R}^{N \times d_B}$ (recipient), let $\mathbf{A}_0 = \mathbf{H}_A - \boldsymbol{1}\bar{\mathbf{h}}_A^\top$ and $\mathbf{B}_0 = \mathbf{H}_B - \boldsymbol{1}\bar{\mathbf{h}}_B^\top$ be column-centered matrices with scalar root-mean-square norms $\sigma_A = \sqrt{\|\mathbf{A}_0\|_F^2 / (N d_A)}$ and $\sigma_B = \sqrt{\|\mathbf{B}_0\|_F^2 / (N d_B)}$. Defining $\tilde{\mathbf{A}} = \mathbf{A}_0 / \sigma_A$ and $\tilde{\mathbf{B}} = \mathbf{B}_0 / \sigma_B$ makes the regularization grid $\lambda \in \{1, 5, 15, 50, 150, 500\}$ invariant to model width and layer norm scale. Minimizing $\|\tilde{\mathbf{B}}\mathbf{M}_\lambda - \tilde{\mathbf{A}}\|_F^2 + \lambda \|\mathbf{M}_\lambda\|_F^2$ yields the primal solution $\mathbf{M}_\lambda = (\tilde{\mathbf{B}}^\top \tilde{\mathbf{B}} + \lambda \mathbf{I}_{d_B})^{-1}\tilde{\mathbf{B}}^\top \tilde{\mathbf{A}}$. By the push-through identity $(\tilde{\mathbf{B}}^\top \tilde{\mathbf{B}} + \lambda \mathbf{I}_{d_B})^{-1}\tilde{\mathbf{B}}^\top = \tilde{\mathbf{B}}^\top(\tilde{\mathbf{B}}\tilde{\mathbf{B}}^\top + \lambda \mathbf{I}_N)^{-1}$, we obtain the dual form in Equation (1). Because $N \in [200, 330]$ is much smaller than $d_B \in [576, 3584]$, solving the $N \times N$ Gram system costs $O(N^3 + N^2 d_B)$ rather than $O(d_B^3)$, finishing five-fold cross-validation in $0.21$ s on CPU. Rescaling by $\sigma_A/\sigma_B$ maps centered recipient states directly to donor coordinates: $\mathbf{B}_0 \mathbf{M} = \sigma_A \tilde{\mathbf{B}}\mathbf{M}_\lambda \approx \mathbf{A}_0$. For any donor probe $\mathbf{w}_A \in \mathbb{R}^{d_A}$, the pullback direction $\mathbf{w}_B = \mathbf{M}\mathbf{w}_A$ satisfies $\mathbf{b}_0^\top \mathbf{w}_B = (\mathbf{M}^\top \mathbf{b}_0)^\top \mathbf{w}_A \approx \mathbf{a}_0^\top \mathbf{w}_A$.

### A.2 Differential GELU Cancellation and Gate-Closure Bounds

Let $\mathrm{GELU}(z) = z\,\Phi(z)$, where $\Phi$ is the standard normal cumulative distribution function. For a class pair with pre-activations $z_{c\pm}(\mathbf{x}) = C(\mathbf{x}) \pm S_c(\mathbf{x})$ and opposite output vectors $\pm a_{\text{cls}}\mathbf{v}_{\text{cls},c}$, the net residual contribution is $$\Delta \mathbf{h}_c(\mathbf{x}) = a_{\text{cls}}\big[\mathrm{GELU}(C + S_c) - \mathrm{GELU}(C - S_c)\big]\mathbf{v}_{\text{cls},c}.$$ On neutral prose, the context gate is scaled so that, for GPT-2 and Pythia-160M, all $2K+1$ pre-activations are at most $-5.5$ on every neutral calibration token. The Pythia-1.4B runs use a looser rule, $C(\mathbf{x}) \le -5.5$ at the $99.5$th percentile. Because class directions are orthogonalized against $\mathbf{w}_{\text{ctx}}$ and normalized on task prompts, $|S_c(\mathbf{x})|$ remains small on prose; for $z \le -4.0$, $|\mathrm{GELU}(z)| < 1.3 \times 10^{-4}$ (and $|\mathrm{GELU}(-5.5)| \approx 1.0 \times 10^{-7}$), so the pair stays nearly silent. On task prompts, $C(\mathbf{x}) \approx 5.0$; whenever $C - |S_c| \ge 2.5$, both $\Phi(C + S_c)$ and $\Phi(C - S_c)$ exceed $0.9938$, giving $$\mathrm{GELU}(C + S_c) - \mathrm{GELU}(C - S_c) = (C + S_c)\Phi(C+S_c) - (C - S_c)\Phi(C-S_c) \approx 2 S_c(\mathbf{x}),$$ with the shared gate magnitude $C(\mathbf{x})$ canceling to first order regardless of prompt-to-prompt variation in $C(\mathbf{x})$.

### A.3 Bias-Free SwiGLU Implicit Constant and Exact RMSNorm Inversion

In bias-free SwiGLU blocks, $\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{down}}(\mathrm{SiLU}(\mathbf{W}_{\text{gate}}\mathbf{x}) \odot \mathbf{W}_{\text{up}}\mathbf{x})$, each unit computes a product of a gated branch and a signed linear branch. To shift class projections $\mathbf{w}_{B,c}^\top \mathbf{x}$ by $-\tau_c$ without an explicit bias term, we fit the ridge constant vector $$\mathbf{u}_{\text{task}} = \arg\min_{\mathbf{u} \in \mathbb{R}^{d_B}} \frac{1}{|\mathcal{X}_{\text{task}}|}\|\mathbf{X}_{\text{task}}\mathbf{u} - \boldsymbol{1}\|_2^2 + \lambda_{\text{const}}\|\mathbf{u}\|_2^2 = \left(\frac{1}{|\mathcal{X}_{\text{task}}|}\mathbf{X}_{\text{task}}^\top\mathbf{X}_{\text{task}} + \lambda_{\text{const}}\mathbf{I}\right)^{-1}\bar{\mathbf{x}}_{\text{task}},$$ with $\lambda_{\text{const}} = 0.05\,\mathrm{tr}(\mathbf{X}_{\text{task}}^\top \mathbf{X}_{\text{task}})/(|\mathcal{X}_{\text{task}}|d_B)$, which yields $\mathbf{u}_{\text{task}}^\top \mathbf{x} \approx 1$ across task prompts (empirical standard deviation $0.0014$–$0.0024$ across SmolLM2 and Qwen2.5). Substituting $\mathbf{W}_{\text{up}}[j_c] = (\mathbf{w}_{B,c} - \tau_c \mathbf{u}_{\text{task}})/(s_c\,\overline{\mathrm{SiLU}(C)})$ produces an expected activation equal to $S_c(\mathbf{x})$ when the gate is open and $\mathrm{SiLU}(-9.5) \approx -7\times 10^{-4}$ when closed.

Next, consider a final RMSNorm layer $\mathrm{RMSNorm}(\mathbf{h}) = \boldsymbol{\gamma} \odot \mathbf{h} / \mathrm{rms}(\mathbf{h})$, where $\mathrm{rms}(\mathbf{h}) = \sqrt{\|\mathbf{h}\|_2^2 / d_B + \epsilon}$. Adding an update $\Delta\mathbf{h} = R\mathbf{v}$ with $\|\mathbf{v}\|_2 = 1$ along an unembedding-aligned direction $\mathbf{v}$ (approximately orthogonal to the base residual $\mathbf{h}$, so $\mathbf{h}^\top \mathbf{v} \approx 0$) increases the denominator to $\mathrm{rms}(\mathbf{h} + R\mathbf{v}) \approx \sqrt{\mathrm{rms}_h^2 + R^2 / d_B}$. To achieve a target logit shift $\Delta_{\text{target}}$ along $\mathbf{v}$ with unit-norm unembedding gain $g = (\boldsymbol{\gamma}\odot \mathbf{v})^\top (\mathbf{W}_{\text{lm}}[t] - \bar{\mathbf{W}}_{\text{lm}})$, we solve $$\frac{R \cdot g}{\sqrt{\mathrm{rms}_h^2 + R^2 / d_B}} = \Delta_{\text{target}} \implies R^2\left(1 - \frac{a^2}{d_B}\right) = a^2\,\mathrm{rms}_h^2, \qquad a = \frac{\Delta_{\text{target}}}{g},$$ which gives Equation (7) directly (with the denominator clamped at $\max(0.25,\, 1 - a^2/d_B)$ to avoid divergence when $a$ approaches $\sqrt{d_B}$). When calibrating the mode unit for full-vocabulary Top-1 accuracy, we extract the top-$8$ non-class competing tokens from base unlabeled logits on $24$ prompts, subtract $\eta\,\mathbf{v}_{\text{comp}}$ from $\mathbf{v}_{\text{mode}}$ ($\eta = 0.65$ on $135\text{M}$–$0.5\text{B}$ CPU models, $\eta = 0.30$ on $1.4\text{B}$–$7.6\text{B}$ GPU models), Gram-Schmidt orthogonalize against $\{\mathbf{v}_{\text{cls},c}\}_{c=1}^K$, search $R_{\text{mode}}$ over a 16-point bounded grid on unlabeled residuals to maximize the mean class-minus-competitor logit margin, and update $\mathrm{rms}_{\text{eff}} = \sqrt{\mathrm{rms}_h^2 + R_{\text{mode}}^2/d_B}$ before solving for $R_{\text{cls}}$.

## Appendix B. Reproducibility Details and Experimental Configurations

##### Hardware and software stack.

All $124\text{M}$–$494\text{M}$ experiments ran on a 4-core x86_64 Linux host (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, `transformers 5.27.1`, `datasets 5.2.0`, `numpy 2.5.5`, `scipy 1.18.1`) in float32, except the cost comparison (Table 5) and the eight-draw gate comparison (Table 4), which ran on a 4-core Kaggle CPU host (`Python 3.13.18`, `PyTorch 2.11.0+cpu`, `transformers 5.20.2`). All $1.4\text{B}$–$7.6\text{B}$ scaling benchmarks ran on Kaggle dual Nvidia Tesla T4 GPUs ($2 \times 15.6$ GB VRAM, `bfloat16` / `float16` inference with gradients disabled via `torch.no_grad`).

| Model Identifier                      | Family             | Layers | Width $d$ | Params | HF Commit SHA (8-char) |
|:--------------------------------------|:-------------------|-------:|----------:|-------:|:-----------------------|
| `openai-community/gpt2`               | GPT-2 (GELU/LN)    |     12 |       768 |   124M | `607a30d7`             |
| `EleutherAI/pythia-160m`              | GPT-NeoX (GELU/LN) |     12 |       768 |   162M | `50f5173d`             |
| `HuggingFaceTB/SmolLM2-135M`          | Llama (SwiGLU/RMS) |     30 |       576 |   135M | `93efa2f0`             |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | Llama (SwiGLU/RMS) |     30 |       576 |   135M | `12fd25f7`             |
| `Qwen/Qwen2.5-0.5B`                   | Qwen2 (SwiGLU/RMS) |     24 |       896 |   494M | `060db649`             |
| `EleutherAI/pythia-1.4b`              | GPT-NeoX (GELU/LN) |     24 |      2048 |  1.41B | `fedc38a1`             |
| `Qwen/Qwen2.5-1.5B`                   | Qwen2 (SwiGLU/RMS) |     28 |      1536 |  1.54B | `8faed761`             |
| `HuggingFaceTB/SmolLM2-1.7B`          | Llama (SwiGLU/RMS) |     24 |      2048 |  1.71B | `effd688a`             |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Llama (SwiGLU/RMS) |     24 |      2048 |  1.71B | `31b70e2e`             |
| `Qwen/Qwen2.5-3B`                     | Qwen2 (SwiGLU/RMS) |     36 |      2048 |  3.09B | `3aab1f19`             |
| `Qwen/Qwen2.5-7B`                     | Qwen2 (SwiGLU/RMS) |     28 |      3584 |  7.62B | `d1497293`             |

**Table 10.** Exact HuggingFace model identifiers, architectures, dimensions, and commit revisions audited in this study.

| Task       | HF Dataset ID                               | $K$ |       Calib/draw | Draws |     Test $n$ | Seeds (calib / test / rnd)   |
|:-----------|:--------------------------------------------|----:|-----------------:|------:|-------------:|:-----------------------------|
| SST-2      | `nyu-mll/glue` (`sst2`)                     |   2 |      64 (32/cls) | 1 / 8 |    200 / 800 | 42, 7 / 42, 123 / 79, 7000+s |
| AG-News    | `fancyzhx/ag_news`                          |   4 |      80 (20/cls) | 1 / 8 |   200 / 1000 | 42, 7 / 42, 123 / 81, 7000+s |
| TREC-6     | `SetFit/TREC-QC`                            |   6 |      72 (12/cls) |     5 |   500 (full) | 42 / official / 7000+s       |
| Emotion-6  | `dair-ai/emotion`                           |   6 |     120 (20/cls) |     5 | 360 (60/cls) | 42 / 123 / 7000+s            |
| DBPedia-14 | `fancyzhx/dbpedia_14`                       |  14 |     210 (15/cls) |     5 | 700 (50/cls) | 42 / 123 / 7000+s            |
| WikiText-2 | `Salesforce/wikitext` (`wikitext-2-raw-v1`) |   – | 120 anch, 16 neu |     – |       30 val | 42                           |
| HellaSwag  | `Rowan/hellaswag` (`validation`)            |   4 |                – |     – |          100 | 42                           |

**Table 11.** Datasets, split sizes, calibration counts per draw, random seeds, and reproduction scripts.

##### Complete hyperparameter settings.

Ridge classifier regularization is chosen via 5-fold cross-validation on donor calibration states over $\lambda_{\text{cls}} \in \{1, 5, 15, 50, 150\}$. Cross-architecture translator regularization is chosen via 5-fold cross-validated $R^2$ over $\lambda \in \{1, 5, 15, 50, 150, 500\}$. Context-gate ridge regularization uses $\mathrm{reg\_frac} = 0.05$ (GELU) and $0.02$ (bias-free SwiGLU), with gate margins scaled to $z \le -5.5$ (GELU; every neutral token for GPT-2 and Pythia-160M, $99.5$th percentile for Pythia-1.4B) and $z \le -9.5$ (SwiGLU; $99.5$th percentile of neutral tokens). Target logit shifts are $\Delta_{\text{mode}} = 10.5$, $\Delta_{\text{cls}} = 7.0$ for GELU circuits. For the GPT-2 LoRA Pareto sweep (`tuned_lora_and_hooks.py`), we adapt layers $10$–$11$ with rank $r=8$, $\alpha=16$, AdamW weight decay $0.01$, cosine learning-rate schedule, seeds $42 + \text{draw}$, learning rates $\{10^{-4}, 3\times 10^{-4}\}$, epochs $\{3, 5, 8\}$, targets $\{\text{MLP}, \text{Attn}\}$, and neutral-KL weights $\lambda_{\text{KL}} \in \{0, 1.0, 2.0\}$, applied every fourth optimizer step on the same $16$ WikiText-2 passages used by TTL.

##### Single-command reproduction.

Running `reproduce_main.py` reproduces the primary SmolLM2-135M-Instruct $\to$ GPT-2 AG-News experiment end-to-end (including the gradient-guard assertion, Base, Label-Bias Removed, Random Control, TTL, TTL Disjoint Prompts, Same-Model Oracle, WikiText-2 PPL, and bit-exact `.ttlpatch.npz` reload). Individual tables and figures map directly to repository scripts:

- Table 2: `benchmark_public.py`; Table 3: `robustness_check.py`.

- Table 4: `tuned_lora_and_hooks.py` and `hardened_gate_check.py`.

- Table 5: `benchmark_cost.py`.

- Table 6: `robustness_swiglu.py`; Table 7: `benchmark_extended_and_scaling.py`.

- Table 8: `kaggle_gpu/ttl_scale_gpu.py`.

- Table 9: `check_capabilities.py` and `test_paraphrase_gate.py`.

- Figures 1–10: `paper/generate_figures.py`.

## Appendix C. Additional Failure Cases and Diagnostics

##### Failed multi-layer generation transfer (Instruct minus Base).

In Smoke Test C (archived under `results/` as `smoke_test_c_results.json`), we tested whether a 1D direction computed as the mean hidden-state difference between SmolLM2-135M-Instruct and SmolLM2-135M-Base could repair GPT-2’s copying loops on $20$ unseen short factual Q&A prompts (`Question: ... Answer:`). Compiling this translated vector into one quiet layer-11 GPT-2 neuron left exact-match accuracy flat at $5.0\%$ ($1/20$), changing mean answer log-probability from $-5.350$ to $-5.306$. Diagnostic inspection revealed two distinct causes: (i) without ChatML delimiters, SmolLM2-135M-Instruct actually trailed SmolLM2-135M-Base on the same raw prompts ($30\%$ vs. $70\%$ EM), corrupting the donor difference vector, and (ii) base GPT-2’s repetitive copying behavior originates in middle-layer induction/attention circuits that a single last-layer MLP edit cannot redirect.

##### Affective-task ceiling (SST-2 and Emotion-6).

Across five benchmarks, affective tasks consistently exhibit weaker transfer than topical or question-type tasks. On Emotion-6 ($K=6$), the donor linear probe inside SmolLM2-135M-Instruct achieves only $42.3\%$ accuracy (compared to $84.9\%$ on AG-News and $76.5\%$ on DBPedia-14), leaving little linearly separable signal to translate; consequently, TTL ($43.3\%$ on GPT-2, $36.9\%$ on Pythia-160M) does not improve reliably over simple label-bias removal ($47.1\%$ and $36.1\%$). Similarly, on SST-2 with Pythia-160M ($8$ draws, $n=800$), TTL ($69.2\% \pm 4.4\%$) matches label-bias removal ($69.6\% \pm 1.1\%$) because recipient class priors account for most of the gain over base accuracy ($52.9\%$).

##### Prose leakage under broad SST-2 paraphrase gates.

In `test_paraphrase_gate.py`, training a single linear context gate on six diverse SST-2 templates (four colon-ended plus two natural-language endings: *“The tone is”* and *“This review sounds”*) raises unseen non-colon Top-1 accuracy from $31.0\%$ to $65.2\%$. However, because natural-language clauses resemble ordinary English prose in GPT-2’s last-layer representation, widening one linear half-space causes false activations on WikiText-2 ($\Delta\text{PPL} = +5.09$) and adversarial non-target colon prompts (KL $= 1.64$, Top-1 agreement drops from $100\%$ to $80\%$). By contrast, AG-News templates retain $\Delta\text{PPL} = -0.22$ under the exact same multi-template procedure because news-classification prompts remain more separable from Wikipedia prose.
