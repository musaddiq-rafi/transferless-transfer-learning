# Transferless Transfer Learning (TTL)

> **Zero-gradient, cross-architecture weight-space compilation and capability transplanting for LLMs.**

TTL tests whether we can break two core assumptions of modern machine learning:
1. Adapting a pretrained model's weights requires **gradient descent** (backpropagation / SFT / LoRA).
2. Transferring weights or learned capabilities between two LLMs requires **identical architectures and hidden dimensions**.

All TTL experiments run inside a strictly gradient-free sandbox ([`sandbox.py`](sandbox.py)) that freezes all parameters (`requires_grad=False`) and physically blocks `torch.Tensor.backward()`.

---

## Core Mechanism

1. **Unsupervised Cross-Architecture Alignment (`fit_cross_arch_translator`):** Using only unlabeled anchor texts and forward passes, compute a closed-form regularized linear translator $M \in \mathbb{R}^{d_B \times d_A}$ mapping between incompatible LLM hidden spaces (e.g., Llama $d=576$ ↔ GPT-2 / GPT-NeoX $d=768$), choosing optimal donor layer and regularization purely via unsupervised 5-fold CV $R^2$.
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

### Smoke Test B — Cross-Architecture Multi-Skill Transplant (`SmolLM2-135M` $d=576$ → `GPT-2` $d=768$)
Both **Sentiment** (60 unseen reviews) and **Science vs. Sports** (40 unseen headlines) installed simultaneously into **6 quiet MLP neurons (`0.00741%`)** with **0 gradients** and **0 labels on `GPT-2`**:

| Method | Sent Bin | Sent Top-1 | Topic Bin | Topic Top-1 | Neutral PPL (Δ) | GPT-2 Labels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 56.7% | 0.0% | 100.0% | 0.0% | 31.79 *(+0.00)* | 0 |
| Random-Direction Control (6n) | 75.0% | 35.0% | 65.0% | 47.5% | 31.81 *(+0.02)* | 0 |
| **TTL Cross-Arch (Generic Anchors Only)** | **85.0%** | **40.0%** | **100.0%** | **80.0%** | **31.79 *(−0.00)*** | **0** |
| **TTL Cross-Arch (Generic + Unlabeled)** | **95.0%** | **48.3%** | **100.0%** | **77.5%** | **31.79 *(−0.00)*** | **0** |
| TTL Same-Model Oracle (`GPT-2`) | 93.3% | 45.0% | 100.0% | 77.5% | 31.79 *(−0.00)* | 32+24 |

### Smoke Test C — 4-Class Subspace Transplant Across 3 LLM Families vs. Well-Tuned LoRA
**Donor:** `HuggingFaceTB/SmolLM2-135M-Instruct` (Llama, 30L, $d=576$) → **Recipients:** `openai-community/gpt2` (GPT-2, 12L, $d=768$) and `EleutherAI/pythia-160m` (GPT-NeoX, 12L, $d=768$). Evaluated on **80 unseen 4-class headlines** (*World / Sports / Business / Science*):

| Method | 4-Way Acc | Top-1 (50k) | Neutral PPL (Δ) | Rec Labels | Backprop | % Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `GPT-2` | 92.5% | 0.0% | 31.79 *(+0.00)* | 0 | 0 | 0.00000% |
| `GPT-2` Random 4-Class Control (9n) | 27.5% | 25.0% | 31.84 *(+0.05)* | 0 | 0 | 0.01112% |
| **`GPT-2` TTL Cross-Arch (`SmolLM2 → GPT-2`)** | **100.0%** | **100.0%** | **31.84 *(+0.05)*** | **0** | **0** | **0.01112%** |
| `GPT-2` Well-Tuned LoRA ($r=8$, L10–11) | 100.0% | 100.0% | 34.22 *(+2.43)* | 48 | 480 | 0.09860% |
| Base `Pythia-160M` (GPT-NeoX) | 70.0% | 0.0% | 34.49 *(+0.00)* | 0 | 0 | 0.00000% |
| `Pythia-160M` Random 4-Class Control (9n) | 56.2% | 56.2% | 34.51 *(+0.03)* | 0 | 0 | 0.00852% |
| **`Pythia-160M` TTL Cross-Arch (`SmolLM2 → Pythia`)** | **100.0%** | **100.0%** | **34.51 *(+0.03)*** | **0** | **0** | **0.00852%** |

*Honest boundary (Part C3):* Pushing a single 1D `SmolLM2-Instruct − Base` vector into `GPT-2` Layer 11 did not fix `GPT-2`'s mid-layer factual Q&A copying loops (`EM 5% → 5%`), confirming that generative loop repair requires multi-layer / attention-circuit edits.

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python smoke_test_a.py   # Zero-gradient task edit vs. AdamW on GPT-2
python smoke_test_b.py   # Cross-architecture transplant: SmolLM2-135M -> GPT-2
python smoke_test_c.py   # 4-class 3-family transplant + LoRA + Instruct-Base diff
```

## Roadmap
- [x] Strictly gradient-free sandbox (`sandbox.py`) supporting GPT-2, GPT-NeoX, and Llama architectures
- [x] Smoke Tests A, B, and C (saved in `results/`)
- [ ] Standard public benchmarks (HuggingFace `SST-2`, `AG-News`, `MNLI`)
- [ ] Pluggable Autonomous LLM Weight-Space Editor (`agent.py`)
- [ ] Scale-up to modern `0.5B–3B` LLMs (`Qwen`, `Gemma`, `Llama 3.2`)
