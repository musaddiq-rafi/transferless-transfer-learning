<!-- Generated from main.tex by build_markdown.py. Do not edit. -->

# Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space

Abdullah Al Musaddiq, S. M. Mahbub Uddin Ahmed · December 2026

## Abstract

Adapting a pretrained language model usually requires gradient-based training on labeled examples, and reusing the weights of one model in another requires both to share an architecture. We ask whether a classification skill can instead be moved between language models of different architectures by writing it directly into the weights of the recipient, without gradients. We present **Transferless Transfer Learning (TTL)**, a closed-form procedure with four steps. TTL (i) fits a linear map between the hidden states of a donor and a recipient on unlabeled text, (ii) uses this map to translate a classifier trained on the donor, (iii) finds the few last-layer MLP units of the recipient that are nearly silent on ordinary text, and (iv) overwrites those units with a small circuit that responds only to the task prompt. We evaluate TTL on SST-2 and AG-News with GPT-2, Pythia-160M, SmolLM2-135M, and Qwen2.5-0.5B. Editing at most $`0.011\%`$ of the weights, TTL outperforms a random-direction control by $`14.5`$ to $`62.5`$ percentage points. Over eight calibration draws, AG-News transfer is stable ($`85.5\%`$ on GPT-2 and $`85.1\%`$ on Pythia-160M). SST-2 transfer is weaker, and on Pythia-160M it does not improve on simply removing the recipient’s label bias. On GPT-2, TTL reaches accuracy similar to that of an untuned rank-8 LoRA with a far smaller change in perplexity, and two TTL skills can be installed together and removed separately. TTL does not repair free-form generation, which marks the limit of editing a single layer.

<div class="center">

**Code and results:** <https://github.com/musaddiq-rafi/transferless-transfer-learning>

</div>

## 1. Introduction

Teaching a pretrained language model a new task normally means training it. Full fine-tuning, low-rank adaptation (LoRA; Hu et al., 2022), and distillation all compute gradients on examples of the task. Methods that avoid training by combining existing weights, such as task arithmetic (Ilharco et al., 2023) and TIES-Merging (Yadav et al., 2023), require all models to share the same architecture. A skill learned by one model therefore cannot be reused directly in a model of a different family.

Two recent lines of work each remove one of these constraints. *Weight-space programming* shows that weights can be edited without gradients: Takehi et al. (2026) report that a frontier language model reduced looping in Qwen3.5-0.8B by changing $`0.016\%`$ of its weights, and later work replaces the language-model editor with closed-form procedures (Zeng et al., 2026; Merzin et al., 2026; Yao, 2026). These methods edit one model using information from that same model. *Cross-architecture alignment* shows that the hidden states of different models are often related by a linear map (Huh et al., 2024; Armstrong et al., 2026; Bosco & Srinivasan, 2026). These methods change activations while the model runs, and leave its weights untouched.

This paper combines the two ideas and asks: *can a classification skill be translated from one language model to another of a different architecture, and stored permanently in the weights of the recipient, without gradients and without giving the recipient any task labels?*

There are two obstacles. First, the models use different coordinate systems. SmolLM2-135M represents a token with $`576`$ numbers and GPT-2 with $`768`$, and even models of equal width arrange similar concepts along different directions. Second, most neurons serve many purposes at once, so overwriting arbitrary neurons damages unrelated abilities.

TTL addresses the first obstacle with a linear map fitted on text that both models read, and the second by writing only to units that are almost silent on ordinary text (Figure 1). A gate keeps the new units silent unless the input looks like a task prompt.

![image](figures/fig0_ttl_overview.png)

**Figure 1.** Overview of TTL. (1) Donor $`A`$ and recipient $`B`$ read the same unlabeled text, and ridge regression fits a map $`\mathbf{M}`$ between their hidden states. (2) The map translates a donor classifier $`\mathbf{W}_A`$ into the recipient’s coordinates. (3) The last-layer MLP units with the smallest output on neutral prose are selected. (4) The translated classifier is written into those units behind a gate that opens only for task prompts. The bars in step 3 are illustrative.

Because an edit can raise accuracy for reasons unrelated to the transferred skill, we pay particular attention to controls. Syed (2026) found that directions mapped across architectures did no better than random ones, and Ding et al. (2026) found that many weight-space edits fix the format of an answer and not its content. We therefore compare against random directions installed in the same circuit, against a baseline that only removes the recipient’s label bias, and against a version in which the alignment text and the donor’s training text do not overlap.

Our contributions are as follows.

1.  We introduce a gradient-free procedure that translates a linear classifier between language models of different architectures and stores it in $`5`$ to $`9`$ MLP units of the recipient (Section 3).

2.  We derive two circuits for this purpose: one for GELU layers with biases, which uses $`2K+1`$ units for $`K`$ classes, and one for bias-free SwiGLU layers, which uses $`K+1`$ units and leaves all tensor shapes unchanged (Section 3.3).

3.  We show that AG-News transfers reliably across four model pairs, and that SST-2 transfer is weaker and partly explained by removing label bias (Sections 4.2, 4.3, and 4.4).

4.  We measure side effects on unrelated text, show that two skills can be stacked and removed separately, and report a negative result on free-form generation (Sections 4.5, 4.6, and 5).

## 2. Related Work

##### Editing the weights of a single model.

Several methods write new behavior into a few MLP units without training. Zeng et al. (2026) reprogram fewer than ten dormant units in the final SwiGLU block to insert a backdoor. Zhu et al. (2026) compile repairs into $`2`$ to $`13`$ gated units and test each repair for regressions. Huang et al. (2026) free redundant units so that new rules can be written into them. Skianis & Likas (2026) study what language-model editors write when asked to install a task. They find that the editors most often write the in-context-learning task vector into the weights, and that programs written separately rarely stack. Merzin et al. (2026) write the effect of a prompt into attention output projections, and Yao (2026) gives a general closed-form framework together with its limits. Sah (2026) compiles exact arithmetic circuits by widening the network. All of these methods edit one model using information from that model. WeightCode (Li et al., 2026) moves an editing *program* between vision transformers by running it again on each target. TTL instead moves a learned classifier from one language model to another.

##### Aligning representations across models.

Independently trained networks often learn representations that are related by simple transformations (Lenc & Vedaldi, 2015; Moschella et al., 2023; Huh et al., 2024). Recent work uses this property to steer one model with directions taken from another. Armstrong et al. (2026) replace the hidden states of a student with mapped teacher states and find almost no correlation ($`r \approx -0.07`$) between alignment quality and behavioral correction. Poppi et al. (2026) transfer safety directions to visual generators, and Bosco & Srinivasan (2026) transfer refusal directions between transformers and state-space models. Syed (2026) transfers misalignment directions between four model families, but reports that random directions work comparably well. These methods act on activations at inference time, whereas TTL writes the mapped directions into the weights. Our random-direction control addresses the concern raised by Syed (2026).

##### Mechanistic basis and model merging.

TTL relies on the view of MLP layers as key–value memories (Geva et al., 2021) and of the residual stream as a shared channel between layers (Elhage et al., 2021). It is related to closed-form factual editing (Meng et al., 2022) and to the finding that a single direction can mediate a behavior (Arditi et al., 2024). Table 1 summarizes how TTL differs from the approaches above.

| Approach | No gradients | No runtime hooks | Same shape | Across architectures | No recipient labels | Stack and remove |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| LoRA (Hu et al., 2022) | ✗ | ✓ | ✓ | ✗ | ✗ | Partial |
| Weight merging (Ilharco et al., 2023; Yadav et al., 2023) | ✓ | ✓ | ✓ | ✗ | ✗ | Partial |
| Cross-model steering (Armstrong et al., 2026; Poppi et al., 2026; Syed, 2026; Bosco & Srinivasan, 2026) | ✓ | ✗ | ✓ | ✓ | Partial | ✗ |
| Single-model weight editing (Takehi et al., 2026; Zeng et al., 2026; Skianis & Likas, 2026; Merzin et al., 2026; Yao, 2026; Huang et al., 2026; Zhu et al., 2026) | ✓ | ✓ | ✓ | ✗ | Partial | Partial |
| Exact circuit grafting (Sah, 2026) | ✓ | ✓ | ✗ | ✗ | ✓ | Partial |
| WeightCode (Li et al., 2026) | ✓ | ✓ | ✓ | Partial | ✗ | ✓ |
| TTL (ours) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Table 1.** Comparison of TTL with related approaches. “Same shape” means that no tensor changes size. “Partial” marks properties that hold only for some methods or settings in a row.

## 3. Method

### 3.1 Problem Setting

We are given two pretrained language models: a *donor* $`A`$ with hidden width $`d_A`$ and a *recipient* $`B`$ with hidden width $`d_B`$. They may differ in width, depth, normalization, activation function, and tokenizer. The task has $`K`$ classes, and each class corresponds to one output token $`t_1, \dots, t_K`$ in the vocabulary of $`B`$.

TTL uses three sets of text: a small labeled calibration set, whose labels are used only on the donor; unlabeled task-formatted prompts $`\mathcal{X}_{\text{task}}`$; and neutral prose $`\mathcal{X}_{\text{neu}}`$ from WikiText-2. All computation uses forward passes and closed-form linear algebra. As a safeguard, our implementation freezes all parameters and makes `Tensor.backward` raise an error.

### 3.2 Aligning the Models and Translating the Classifier

Both models read the same $`N`$ unlabeled texts, consisting of prose and task-formatted prompts. For each text we record the input to the MLP at the final token, after normalization. This gives $`\mathbf{H}_A^{(\ell)} \in \mathbb{R}^{N \times d_A}`$ at donor layer $`\ell`$ and $`\mathbf{H}_B \in \mathbb{R}^{N \times d_B}`$ at the last recipient layer. We subtract the column means and divide by the root-mean-square norms $`\sigma_A`$ and $`\sigma_B`$ to obtain $`\tilde{\mathbf{H}}_A`$ and $`\tilde{\mathbf{H}}_B`$. Ridge regression in its dual form then gives the map
``` math
\begin{equation}
    \mathbf{M}_\lambda = \tilde{\mathbf{H}}_B^\top \left( \tilde{\mathbf{H}}_B \tilde{\mathbf{H}}_B^\top + \lambda \mathbf{I}_N \right)^{-1} \tilde{\mathbf{H}}_A \in \mathbb{R}^{d_B \times d_A}, \qquad \mathbf{M} = \frac{\sigma_A}{\sigma_B} \mathbf{M}_\lambda.
\end{equation}
```

On the donor alone, we fit a $`K`$-class ridge classifier $`\mathbf{W}_A \in \mathbb{R}^{d_A \times K}`$ to the labeled calibration set. Multiplying by $`\mathbf{M}`$ expresses its class directions in the coordinates of the recipient:
``` math
\begin{equation}
    \mathbf{W}_B = \mathrm{col\text{-}norm}(\mathbf{M}\mathbf{W}_A) \in \mathbb{R}^{d_B \times K}.
\end{equation}
```
For each class direction $`\mathbf{w}_{B,c}`$, a threshold $`\tau_c`$ and a scale $`s_c`$ are set to the mean and standard deviation of $`\mathbf{X}_{\text{task},B}\,\mathbf{w}_{B,c}`$ over the unlabeled task prompts.

##### Hyperparameters.

We choose $`\lambda \in \{1, 5, 15, 50, 150, 500\}`$ by five-fold cross-validated $`R^2`$ on the unlabeled texts. The donor layer is chosen by the same criterion for the SwiGLU models. For GPT-2 and Pythia-160M we fix donor layer $`27`$, which had the highest $`R^2`$ on $`100`$ generic sentences in a preliminary experiment. Section 4.3 shows that this choice matters.

##### Possible label leakage.

Unless stated otherwise, the task prompts used to fit $`\mathbf{M}`$ are the ones on which the donor classifier was trained. The recipient never receives labels, but the donor classifier fits its own training prompts almost perfectly, so $`\mathbf{M}\mathbf{W}_A`$ could carry label information about them. Section 4.3 repeats the transfer with separate prompts to test for this effect.

### 3.3 Writing the Classifier into Quiet Units

Each unit in an MLP layer can be read as a key–value pair (Geva et al., 2021): its input weights decide when it fires, and its output weights decide what it then adds to the residual stream. Some units are almost silent on ordinary text and can be overwritten at little cost. We rank the units $`j`$ of the last recipient layer by their expected output norm on neutral prose,
``` math
\begin{equation}
    \mathrm{Impact}(j) = \mathbb{E}_{t \sim \mathcal{X}_{\text{neu}}}\big[|h_j(t)|\big]\, \|\mathbf{w}_{\text{out},j}\|_2,
\end{equation}
```
and overwrite only the lowest-ranked ones.

The new units must stay silent on ordinary text and must produce a *signed* score for each class on task prompts. Both circuits below achieve this by combining a gate $`C(\mathbf{x})`$, which detects task prompts, with class scores $`S_c(\mathbf{x}) = (\mathbf{w}_{B,c}^\top \mathbf{x} - \tau_c)/s_c`$ (Figure 2).

![image](figures/fig0_quiet_neuron_mechanism.png)

**Figure 2.** How the circuits combine a gate with a signed class score. (a) On neutral text the gate score is strongly negative, so GELU and SiLU are close to zero. (b) A pair of GELU units outputs approximately $`2S_c`$ when the gate is open ($`C=5`$) and nothing when it is closed ($`C=-5.5`$). (c) A single SwiGLU unit multiplies the two quantities directly (open: $`C=5`$; closed: $`C=-9.5`$). All curves are computed from the unit equations.

##### GELU circuit ($`2K+1`$ units).

GPT-2 and Pythia-160M use $`\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{out}}\,\mathrm{GELU}(\mathbf{W}_{\text{in}}\mathbf{x} + \mathbf{b})`$. We fit the gate $`C(\mathbf{x}) = \beta_{\text{ctx}}(\mathbf{w}_{\text{ctx}}^\top \mathbf{x} - \tau_{\text{ctx}})`$ by ridge regression to separate task prompts from neutral prose, and scale it so that $`C(\mathbf{x}) \le -5.5`$ on every neutral calibration token, where $`\mathrm{GELU}(-5.5) \approx -10^{-7}`$. The class directions are made orthogonal to $`\mathbf{w}_{\text{ctx}}`$. A GELU unit cannot output large negative values, so each class uses two units with opposite signs:
``` math
\begin{equation}
    z_{c\pm}(\mathbf{x}) = C(\mathbf{x}) \pm S_c(\mathbf{x}), \quad \mathbf{v}_{c\pm} = \pm a_{\text{cls}}\mathbf{v}_{\text{cls},c} \implies \mathrm{GELU}(C + S_c) - \mathrm{GELU}(C - S_c) \approx 2 S_c(\mathbf{x}).
\end{equation}
```
The approximation holds when the gate is open ($`C \gg 2`$), and the gate value cancels within each pair. The output direction $`\mathbf{v}_{\text{cls},c} \propto \mathrm{zero\text{-}mean}(\boldsymbol{\gamma} \odot (\mathbf{W}_{\text{lm}}[t_c] - \bar{\mathbf{W}}_{\text{lm}}))`$ raises the logit of class token $`t_c`$, where $`\boldsymbol{\gamma}`$ is the scale of the final LayerNorm. One further unit, the *mode unit*, raises all $`K`$ class tokens together and subtracts the mean class logits of the recipient on the unlabeled prompts.

##### SwiGLU circuit ($`K+1`$ units).

SmolLM2 and Qwen2.5 use $`\mathrm{MLP}(\mathbf{x}) = \mathbf{W}_{\text{down}}(\mathrm{SiLU}(\mathbf{W}_{\text{gate}}\mathbf{x}) \odot (\mathbf{W}_{\text{up}}\mathbf{x}))`$ without biases. The product already separates a gate from a signed value, so one unit per class is enough. Zeng et al. (2026) give both branches the same direction in order to emit a fixed token; we give them different directions so that the output follows the class score.

Without biases, the threshold $`\tau_c`$ must be expressed as a linear function of the input. We therefore solve $`(\mathbf{X}_{\text{task}}^\top \mathbf{X}_{\text{task}} + \lambda \mathbf{I})\,\mathbf{u}_{\text{task}} = \mathbf{X}_{\text{task}}^\top \boldsymbol{1}`$ for a vector $`\mathbf{u}_{\text{task}}`$ whose product with any task prompt is close to one; on the calibration prompts its standard deviation is between $`0.0014`$ and $`0.0024`$. The gate $`\mathbf{w}_{\text{gate}}`$ comes from a weighted ridge regression without centering, with $`\mathbf{w}_{\text{gate}}^\top \mathbf{x} \le -9.5`$ on neutral text, where $`\mathrm{SiLU}(-9.5) \approx -7\times 10^{-4}`$. The unit $`j_c`$ for class $`c`$ is
``` math
\begin{equation}
    \mathbf{W}_{\text{gate}}[j_c] = \beta_{\text{gate}}\mathbf{w}_{\text{gate}}, \qquad \mathbf{W}_{\text{up}}[j_c] = \frac{\mathbf{w}_{B,c} - \tau_c \mathbf{u}_{\text{task}}}{s_c \cdot \overline{\mathrm{SiLU}(C)}}, \qquad \mathbf{W}_{\text{down}}[:, j_c] = R_{\text{cls}}\,\mathbf{v}_{\text{cls},c},
\end{equation}
```
and the mode unit uses $`\mathbf{W}_{\text{up}}[j_0] \propto \mathbf{u}_{\text{task}}`$. Adding an update of norm $`R`$ also increases the denominator of the final RMSNorm. We compensate for this in closed form, using the root mean square $`\mathrm{rms}_h`$ of the residual before normalization:
``` math
\begin{equation}
    R = \frac{a \cdot \mathrm{rms}_h}{\sqrt{\max(0.25,\; 1 - a^2 / d_B)}}, \qquad a = \frac{\Delta_{\text{target}}}{\mathrm{gain}},
\end{equation}
```
where $`\Delta_{\text{target}}`$ is the desired change in logit.

##### Patches.

The result is stored as a *patch*: a file of $`21`$ to $`48`$ KB that lists the layer, the unit indices, and the new weights. Patches for different tasks use different units. A patch does not store the original weights, so removing one means reloading the base checkpoint and applying the remaining patches.

### 3.4 Worked Example

Suppose the AG-News classifier has been written into nine units of GPT-2. For the input `def add(a, b):`, the hidden state does not resemble a news prompt. The gate score is strongly negative, all nine units output almost zero, and GPT-2 continues the code as before. For the input `Headline: NASA launches a new Mars rover. Category:`, the gate opens. The unit pairs score the hidden state along the four translated class directions, and the highest score raises the logit of `Sci/Tech`. Both cases are ordinary forward passes of the edited model.

## 4. Experiments

### 4.1 Setup

##### Models and data.

We use four model families: SmolLM2-135M (Llama architecture, $`30`$ layers, $`d=576`$), GPT-2 ($`12`$ layers, $`d=768`$), Pythia-160M (GPT-NeoX architecture, $`12`$ layers, $`d=768`$), and Qwen2.5-0.5B ($`24`$ layers, $`d=896`$). The first and last use SwiGLU and RMSNorm; the other two use GELU and LayerNorm. The tasks are SST-2 ($`200`$ validation examples; $`64`$ calibration examples) and AG-News ($`200`$ test examples, or $`120`$ when Qwen2.5-0.5B is the recipient; $`80`$ calibration examples). Perplexity is measured on $`30`$ validation passages of WikiText-2. Calibration and test examples do not overlap.

##### Baselines.

We compare TTL with four alternatives.

- *Base*: the unedited recipient.

- *Random control*: the same units, gate, mode unit, and output directions as TTL, with $`\mathbf{W}_B`$ replaced by one draw of random Gaussian unit vectors. This tests whether the translated directions matter.

- *Same-model oracle*: our circuit with a classifier fitted to labels on the recipient itself.

- *LoRA*: rank $`8`$ and $`\alpha=16`$ on the MLPs of layers $`10`$ and $`11`$ of GPT-2, trained with AdamW (learning rate $`3\times 10^{-4}`$, cosine decay) for $`512`$ steps on SST-2 and $`640`$ on AG-News.

We did not tune LoRA, and it receives neither neutral text nor a penalty for changing unrelated behavior. TTL fits its gate on neutral text, so comparisons of side effects reflect this difference as well as the editing method.

##### Metrics.

*$`K`$-way accuracy* picks the class token with the highest logit. *Top-1 accuracy* is stricter and requires the correct class token to be the most likely token in the whole vocabulary. Base models score zero on it because they rarely predict a class token first.

### 4.2 Transfer from SmolLM2 to GPT-2 and Pythia

![image](figures/fig1_cross_arch_public_benchmarks.png)

**Figure 3.** Transfer from SmolLM2-135M-Instruct to GPT-2 and Pythia-160M. (a, b) $`K`$-way accuracy on $`200`$ test examples for one calibration draw. Error bars are $`95\%`$ binomial intervals over test examples, and dotted lines mark chance. (c) Change in WikiText-2 perplexity on GPT-2; lower is better.

| Method | $`K`$-way (%) | Top-1 (%) | $`\Delta`$PPL | Labels | Gradient steps | Weights edited (%) |
|:---|---:|---:|---:|---:|---:|---:|
| *SST-2, GPT-2* |  |  |  |  |  |  |
| Base | 59.0 | 0.0 | — | 0 | 0 | 0 |
| Random control | 46.0 | 46.0 | +0.45 | 0 | 0 | 0.0062 |
| TTL | 76.5 | 76.5 | +0.40 | 0 | 0 | 0.0062 |
| Same-model oracle | **80.5** | 80.5 | +0.02 | 64 | 0 | 0.0062 |
| LoRA | 74.5 | 74.5 | +18.63 | 64 | 512 | 0.0986 |
| *SST-2, Pythia-160M* |  |  |  |  |  |  |
| Base | 53.0 | 0.0 | — | 0 | 0 | 0 |
| Random control | 57.0 | 57.0 | +4.47 | 0 | 0 | 0.0047 |
| TTL | 71.5 | 71.5 | +1.56 | 0 | 0 | 0.0047 |
| Same-model oracle | **73.0** | 73.0 | +2.00 | 64 | 0 | 0.0047 |
| *AG-News, GPT-2* |  |  |  |  |  |  |
| Base | 64.0 | 0.0 | — | 0 | 0 | 0 |
| Random control | 21.5 | 20.0 | −0.22 | 0 | 0 | 0.0111 |
| TTL | **84.0** | 83.5 | −0.22 | 0 | 0 | 0.0111 |
| Same-model oracle | 80.5 | 80.0 | −0.22 | 80 | 0 | 0.0111 |
| LoRA | **84.0** | 84.0 | +19.45 | 80 | 640 | 0.0986 |
| *AG-News, Pythia-160M* |  |  |  |  |  |  |
| Base | 50.0 | 0.0 | — | 0 | 0 | 0 |
| Random control | 44.0 | 44.0 | +0.04 | 0 | 0 | 0.0085 |
| TTL | **84.5** | 84.5 | +0.04 | 0 | 0 | 0.0085 |
| Same-model oracle | 82.5 | 82.5 | +0.04 | 80 | 0 | 0.0085 |

**Table 2.** Transfer from SmolLM2-135M-Instruct to GPT-2 and Pythia-160M (one calibration draw, $`200`$ test examples). $`\Delta`$PPL is the change in WikiText-2 perplexity from the base model ($`72.59`$ for GPT-2, $`69.56`$ for Pythia-160M). “Labels” counts the labeled examples given to the recipient. Bold marks the highest $`K`$-way accuracy in each block.

Figure 3 and Table 2 report transfer from SmolLM2-135M-Instruct. With one draw and $`200`$ test examples, the standard error of an accuracy is about $`3`$ points, so small differences should not be interpreted.

##### The translated directions carry task information.

TTL exceeds the random control in all four settings: by $`30.5`$ points (SST-2) and $`62.5`$ points (AG-News) on GPT-2, and by $`14.5`$ and $`40.5`$ points on Pythia-160M. The two methods share everything except the class directions, so the gap comes from the directions themselves and not from the output format.

##### TTL is close to the same-model oracle.

TTL is slightly above the oracle on AG-News and slightly below it on SST-2. All four differences are at most $`4`$ points, which is within the noise of a single draw.

##### TTL changes perplexity less than LoRA.

On GPT-2, TTL and LoRA have similar accuracy; the difference on SST-2 amounts to four test examples. LoRA raises WikiText-2 perplexity by $`18.63`$ and $`19.45`$, whereas TTL changes it by $`+0.40`$ and $`-0.22`$. As noted above, only TTL is given neutral text to preserve.

### 4.3 Robustness

![image](figures/fig5_robustness.png)

**Figure 4.** Accuracy over eight calibration draws on larger test samples ($`800`$ examples for SST-2, $`1000`$ for AG-News). Each dot is one draw, vertical ticks are means, and dotted lines mark chance. Section 4.3 defines the variants.

| Method | SST-2, GPT-2 | SST-2, Pythia-160M | AG-News, GPT-2 | AG-News, Pythia-160M |
|:---|:--:|:--:|:--:|:--:|
| Base | 59.9 | 52.9 | 67.6 | 53.6 |
| Base, label bias removed (no edit) | 70.1 $`\pm`$ 1.7 | 69.6 $`\pm`$ 1.1 | 69.4 $`\pm`$ 0.6 | 60.3 $`\pm`$ 0.3 |
| Random control | 45.3 $`\pm`$ 5.5 | 52.3 $`\pm`$ 4.4 | 26.5 $`\pm`$ 7.6 | 24.4 $`\pm`$ 8.0 |
| TTL | 75.6 $`\pm`$ 3.7 | 69.2 $`\pm`$ 4.4 | 85.5 $`\pm`$ 0.7 | 85.1 $`\pm`$ 0.8 |
| TTL, disjoint prompts | 73.0 $`\pm`$ 4.5 | 67.5 $`\pm`$ 4.2 | 85.5 $`\pm`$ 0.7 | 85.4 $`\pm`$ 1.0 |
| TTL, prose only | 63.5 $`\pm`$ 4.1 | 59.5 $`\pm`$ 3.4 | 82.6 $`\pm`$ 1.1 | 82.3 $`\pm`$ 0.9 |
| Same-model oracle | 76.0 $`\pm`$ 1.7 | 68.1 $`\pm`$ 2.4 | 84.2 $`\pm`$ 1.8 | 82.3 $`\pm`$ 2.7 |
| Donor classifier (in donor) | 74.7 $`\pm`$ 3.8 | 74.7 $`\pm`$ 3.8 | 84.9 $`\pm`$ 1.0 | 84.9 $`\pm`$ 1.0 |

**Table 3.** $`K`$-way accuracy (%) over eight calibration draws, as mean $`\pm`$ standard deviation. Test samples have $`800`$ examples for SST-2 and $`1000`$ for AG-News. The donor classifier is evaluated inside the donor and involves no transfer.

The previous results use one calibration draw. We repeat the transfers to GPT-2 and Pythia-160M over eight disjoint draws on larger test samples and add three checks (Figure 4, Table 3).

##### Does label leakage explain the result?

In the first draw, the donor classifier labels $`100\%`$ (SST-2) and $`96\%`$ (AG-News) of its own training prompts correctly, so reusing those prompts for alignment could leak labels. In the *disjoint prompts* variant, alignment and calibration use different unlabeled prompts. AG-News accuracy does not change ($`85.5\%`$ and $`85.4\%`$), whereas SST-2 accuracy falls slightly, to $`73.0\%`$ and $`67.5\%`$. In the *prose only* variant, alignment uses no task prompts at all. Accuracy is lower in every setting and falls most on SST-2 ($`63.5\%`$ and $`59.5\%`$), so unlabeled task prompts are useful for alignment.

##### Does removing label bias explain the result?

Base models prefer some class tokens regardless of the input, and the mode unit of TTL removes this preference. To measure how much this contributes, we subtract the mean class logits from the unedited model. On SST-2 this alone reaches $`70.1\%`$ on GPT-2 and $`69.6\%`$ on Pythia-160M. It therefore explains much of the TTL gain on GPT-2 and all of it on Pythia-160M. On AG-News it reaches only $`69.4\%`$ and $`60.3\%`$, well below TTL.

##### How sensitive is TTL to the donor layer?

On the texts used here, alignment $`R^2`$ would select layer $`20`$ in all four settings instead of layer $`27`$. On the $`200`$-example test sets, layer $`20`$ gives lower accuracy each time: $`64.5\%`$ against $`76.5\%`$ (SST-2, GPT-2), $`67.5\%`$ against $`71.5\%`$ (SST-2, Pythia-160M), $`82.5\%`$ against $`84.0\%`$ (AG-News, GPT-2), and $`82.0\%`$ against $`84.5\%`$ (AG-News, Pythia-160M). Alignment quality alone is therefore not a reliable criterion. Cross-validated accuracy of the donor classifier, which needs no recipient labels, favors layer $`28`$.

### 4.4 Transfer Between SwiGLU Models

![image](figures/fig4_modern_swiglu_bidirectional.png)

**Figure 5.** AG-News transfer between two SwiGLU models, using five units ($`200`$ test examples in (a), $`120`$ in (b)). Error bars are $`95\%`$ binomial intervals over test examples.

| Method | $`K`$-way (%) | Top-1 (%) | $`\Delta`$PPL | Labels | Weights edited (%) |
|:---|---:|---:|---:|---:|---:|
| *Qwen2.5-0.5B $`\to`$ SmolLM2-135M* |  |  |  |  |  |
| Base | 65.5 | 0.0 | — | 0 | 0 |
| Random control | 30.0 | 5.0 | −0.01 | 0 | 0.0064 |
| TTL | 84.0 | 31.5 | −0.01 | 0 | 0.0064 |
| Same-model oracle | **85.0** | 34.5 | −0.01 | 80 | 0.0064 |
| *SmolLM2-135M $`\to`$ Qwen2.5-0.5B* |  |  |  |  |  |
| Base | 57.5 | 0.0 | — | 0 | 0 |
| Random control | 29.2 | 16.7 | +0.00 | 0 | 0.0027 |
| TTL | 77.5 | 64.2 | +0.00 | 0 | 0.0027 |
| Same-model oracle | **81.7** | 60.8 | +0.00 | 80 | 0.0027 |

**Table 4.** AG-News transfer between SwiGLU models with five edited units. $`\Delta`$PPL is the change in WikiText-2 perplexity from the base model ($`39.43`$ for SmolLM2-135M, $`26.59`$ for Qwen2.5-0.5B). Bold marks the highest $`K`$-way accuracy in each block.

The SwiGLU circuit works in both directions between Qwen2.5-0.5B and SmolLM2-135M (Figure 5, Table 4). TTL exceeds the random control by $`54.0`$ and $`48.3`$ points and stays within about $`4`$ points of the same-model oracle, while perplexity changes by about $`0.01`$ or less. Top-1 accuracy is clearly lower than $`K`$-way accuracy, especially on SmolLM2-135M ($`31.5\%`$ against $`84.0\%`$). There the circuit ranks the classes correctly but often does not raise the class token above every other token.

### 4.5 Side Effects on Other Text

![image](figures/fig2_capability_preservation.png)

**Figure 6.** Side effects of installing AG-News in GPT-2. (a, b) Perplexity on unrelated text; lower is better. (c, d) Change in next-token predictions on $`20`$ prompts that end in a colon but are not news prompts. “Std.” and “hard.” are the standard and hardened gates.

| Model | AG-News (%) | HellaSwag (%) | Facts (%) | Code perplexity | WikiText-2 perplexity | Colon KL | Colon agree (%) | Colon false trig. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 64.0 | 21.0 | 32.0 | 24.32 | 72.59 | — | — | — |
| TTL, standard gate | 84.0 | 22.0 | 36.0 | 23.86 | 72.37 | 0.026 | 95.0 | 2/20 |
| TTL, hardened gate | 83.5 | 22.0 | 36.0 | 23.86 | 72.37 | 0.024 | 95.0 | 1/20 |
| LoRA | 84.0 | 20.0 | 36.0 | 32.25 | 92.04 | 1.952 | 40.0 | — |

**Table 5.** Side effects of installing AG-News in GPT-2. KL, agreement, and false triggers are measured on $`20`$ colon-ended prompts from other tasks. Agreement is the share of prompts whose most likely next token is unchanged. A false trigger is a prompt on which at least one edited unit becomes active.

We next test whether installing AG-News in GPT-2 affects unrelated behavior. The hardest cases for the gate are prompts that end in a colon, as the news prompts do, but belong to other tasks, such as `Answer:` or a Python function header.

TTL leaves factual recall and both perplexities close to the base model (Figure 6, Table 5). HellaSwag is uninformative here, because the base model scores below the $`25\%`$ expected by chance. On the colon-ended prompts, the mean KL divergence from the base model is at most $`0.026`$ nats for TTL and $`1.952`$ nats for LoRA, and the most likely token is unchanged on $`95\%`$ and $`40\%`$ of prompts, respectively.

Adding ten unlabeled colon-ended prompts to the gate calibration (the *hardened* gate) reduces false triggers from two prompts to one. Some of these calibration prompts resemble the evaluation prompts, so this small improvement may not carry over to unrelated ones.

### 4.6 Installing and Removing Two Skills

![image](figures/fig3_continual_stacking_vs_lora.png)

**Figure 7.** Installing SST-2, then AG-News, and then removing SST-2 in one GPT-2 model. Merged sequential LoRA has no removal step.

| State                     | SST-2 | AG-News | Perplexity |
|:--------------------------|------:|--------:|-----------:|
| Base                      |  59.0 |    64.0 |      72.59 |
| TTL: + SST-2              |  76.5 |    64.0 |      72.72 |
| TTL: + SST-2 + AG-News    |  76.5 |    83.5 |      72.81 |
| TTL: SST-2 removed        |  59.0 |    83.5 |      72.68 |
| LoRA: SST-2               |  74.5 |    65.0 |      91.23 |
| LoRA: SST-2, then AG-News |  51.0 |    82.0 |     110.85 |

**Table 6.** Accuracy (%) and WikiText-2 perplexity of one GPT-2 model as skills are added and removed.

Training one model on tasks in sequence often erases the earlier task, and separately written weight edits can also interfere (Skianis & Likas, 2026). TTL avoids overlap by giving each skill its own units and its own gate. We install SST-2 ($`5`$ units) and then AG-News ($`9`$ other units) in one GPT-2 model (Figure 7, Table 6).

SST-2 accuracy stays at $`76.5\%`$ after AG-News is added, and removing SST-2 leaves AG-News at $`83.5\%`$. Under the same sequence, training a single LoRA adapter on both tasks lowers SST-2 accuracy from $`74.5\%`$ to $`51.0\%`$ and raises perplexity by $`38.26`$, compared with $`0.22`$ for TTL. Keeping a separate adapter for each task would avoid this forgetting, but would require choosing the adapter at inference time.

### 4.7 Tool Interface

The repository exposes each step of TTL as a tool that a language-model agent can call. We tested this interface with a fixed script of $`10`$ tool calls, with no language model making decisions. The script inspects both models, selects donor layer $`28`$, installs AG-News in GPT-2, detects false triggers on $`10\%`$ of the colon-ended prompts, rolls back, and reinstalls the skill with the hardened gate. Accuracy on an $`80`$-example split rises from $`57.5\%`$ to $`80.0\%`$. This confirms that the tools work together; it does not evaluate an autonomous agent.

## 5. Discussion and Limitations

##### TTL transfers classification, not generation.

We also tried to transfer a general behavior: the average difference between the hidden states of the instruction-tuned and base versions of SmolLM2-135M, written into one unit of GPT-2. On $`20`$ unseen factual questions, exact-match accuracy stayed at $`5.0\%`$, and the mean log-probability of the answer changed only from $`-5.350`$ to $`-5.306`$. Two causes seem likely. The prompts lacked the chat format that the instruction-tuned donor expects; without it, this donor was worse than its own base version ($`30\%`$ against $`70\%`$). In addition, GPT-2 tends to fall into copying loops that arise in its middle layers, which an edit to the last layer cannot reach. Yao (2026) describes a related limit for edits made with forward passes only.

##### The gate depends on the prompt wording.

When a sentiment prompt was paraphrased, the two classes remained separable ($`88.3\%`$ two-way accuracy), but top-1 accuracy fell from $`65.0\%`$ to $`16.7\%`$, which suggests that the gate no longer opened fully. Skianis & Likas (2026) report the same weakness for other weight edits.

##### Scope of the evidence.

We study two classification tasks and models of at most $`494`$ million parameters. Only the transfers to GPT-2 and Pythia-160M are repeated over calibration draws. The LoRA, SwiGLU, side-effect, and stacking results use a single seed, and LoRA was not tuned. Larger models, more tasks, and tuned baselines with a retention penalty are the most important next steps.

##### Misuse.

Small edits to silent units are hard to notice and can hide a backdoor (Zeng et al., 2026). Distributing edits as explicit patch files, together with regression tests (Zhu et al., 2026), makes them easier to audit, but does not prevent misuse.

## 6. Conclusion

We presented TTL, a gradient-free method that translates a classifier from one language model to another of a different architecture and stores it in a few nearly silent units of the recipient. On AG-News the method is reliable: it works across four model pairs, holds over calibration draws for the two pairs we repeated, and does not depend on label leakage. On SST-2 it is weaker, and correcting label bias explains much of the gain. The edits have little effect on unrelated text, and two skills can be installed and removed independently. The method is limited to skills that can be read linearly from the last layer; extending it to skills that involve several layers remains open.

## References

- A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, and N. Nanda. Refusal in language models is mediated by a single direction. *arXiv:2406.11717*, 2024.

- M. Armstrong, N. Ayoobi, and A. Mukherjee. Thinking in different spaces: Domain-specific latent geometry survives cross-architecture translation. *Proc. EMNLP*, pp. 8004–8017, 2026.

- P. C. Bosco and G. Srinivasan. Locating and steering refusal beyond attention. *arXiv:2609.04721*, 2026.

- K. Ding, Z. Huang, H. Chen, Y. Zhang, L. Qin, and H. Wang. Can weight-space programming replace GRPO for LLM post-training? *arXiv:2612.25872*, 2026.

- N. Elhage, N. Nanda, C. Olsson, et al. A mathematical framework for transformer circuits. *Transformer Circuits Thread*, 2021.

- M. Geva, R. Schuster, J. Berant, and O. Levy. Transformer feed-forward layers are key-value memories. *Proc. EMNLP*, 2021.

- E. J. Hu, Y. Shen, P. Wallis, et al. LoRA: Low-rank adaptation of large language models. *ICLR*, 2022.

- Z. Huang, X. Yang, Y. Guo, K. Xu, J. Zeng, Y. Tong, D. Fang, W. Yin, X. Cao, and X.-X. Long. NeuroCRISPR: A weight-space programming system via generalized Schur-complement absorption. *arXiv:2612.29914*, 2026.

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
