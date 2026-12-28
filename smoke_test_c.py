"""
Smoke Test C — Beyond Binary: Multi-Dimensional & Behavioral Cross-Architecture Transfer.

Tests THREE major upgrades over Smoke Test B:
  C1. 4-Class Multi-Dimensional Subspace Transplant across 3 DIFFERENT LLM Families:
        Donor A:      HuggingFaceTB/SmolLM2-135M-Instruct (Llama arch, 30L, d=576)
        Recipient B1: openai-community/gpt2               (GPT-2 arch, 12L, d=768)
        Recipient B2: EleutherAI/pythia-160m              (GPT-NeoX arch, 12L, d=768)
      Transplants a 4-way news topic subspace (" world", " sports", " business", " science")
      into 9 quiet MLP neurons (0.011% of GPT-2 / 0.0085% of Pythia) with ZERO gradients
      and ZERO task labels ever shown to either Recipient!

  C2. Fair Well-Tuned LoRA Baseline on GPT-2:
      Rank-8 LoRA adapters on Layers 10 & 11 MLPs trained with AdamW + cosine schedule
      on the 48 labeled examples (vs. 0 labels & 0 gradients for TTL Cross-Arch).

  C3. True Zero-Label Model-Diff Transplant (SmolLM2-Instruct minus SmolLM2-Base -> GPT-2):
      Zero task labels ANYWHERE! Extracts the pure post-training behavioral shift
      Delta_A = mean(h_Instruct - h_Base) in SmolLM2 (d=576), pushes it forward across
      architectures via M_{A->B}^T into GPT-2 (d=768), and folds it into 1 quiet MLP neuron
      (0.0012% of GPT-2). Evaluated on 20 unseen factual Q&A prompts (correct-answer log-prob,
      exact-match generation, random-delta control, and neutral English perplexity).
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from sandbox import GradientForbiddenError, SandboxStats, TTLSandbox
from smoke_test_a import NEUTRAL_CALIB, NEUTRAL_TEST, ridge_discriminant
from smoke_test_b import GENERIC_UNLABELED_ANCHORS, fit_cross_arch_translator

# ==============================================================================
# 1. Part C1 Dataset: 4-Class News Headlines (World / Sports / Business / Science)
#    Completely disjoint: 48 Calibration (12/class) + 80 Unseen Held-Out Test (20/class)
# ==============================================================================

CLASSES = [" world", " sports", " business", " science"]

CALIB_4WAY: Dict[str, List[str]] = {
    " world": [
        "European foreign ministers gather in Brussels to negotiate a new border security treaty.",
        "United Nations peacekeepers deploy additional observers along the disputed northern ceasefire line.",
        "Voters across Brazil head to polling stations for a closely contested presidential runoff.",
        "Diplomatic envoys from Tokyo and Seoul resume bilateral trade and maritime talks.",
        "Parliamentary leaders in Ottawa approve emergency relief funding after severe coastal floods.",
        "African Union delegates sign a regional energy corridor agreement at the Addis Ababa summit.",
        "Protesters march peacefully through central Madrid calling for regional housing reforms.",
        "Prime ministers of four Nordic countries announce joint Arctic shipping safety patrols.",
        "International mediators broker a prisoner exchange between rival factions in Geneva.",
        "Local authorities in northern India open temporary shelters ahead of the monsoon surge.",
        "The Greek parliament ratifies a Mediterranean maritime conservation accord with neighboring states.",
        "Ambassadors convene at the Hague to review international water-sharing treaties.",
    ],
    " sports": [
        "The striker curled a free kick into the top corner in stoppage time to win the derby.",
        "The rookie point guard posted a triple-double in his playoff debut against Boston.",
        "She broke the national marathon record by twelve seconds despite strong headwinds.",
        "A fifth-set tiebreak ace sealed the Grand Slam tennis title on center court.",
        "The quarterback threw four touchdown passes in a dominant divisional victory.",
        "Their closer struck out the side in the ninth inning to preserve a one-run lead.",
        "The cyclist attacked on the final mountain climb to claim the yellow jersey.",
        "The goalie made thirty-eight saves to shut out the defending hockey champions.",
        "The sprinter clocked a personal best in the 200-meter world championship semifinals.",
        "The coach drew up a buzzer-beating three-pointer with four seconds left in overtime.",
        "The heavyweight challenger landed a crisp left hook in the seventh round for a knockout.",
        "The rowing crew surged past two rivals in the final five hundred meters for Olympic gold.",
    ],
    " business": [
        "Quarterly retail revenue climbed fourteen percent as e-commerce sales beat Wall Street forecasts.",
        "The central bank held benchmark interest rates steady while signaling slower inflation ahead.",
        "Two rival semiconductor suppliers announced a twelve-billion-dollar merger pending antitrust review.",
        "Airline shares rallied sharply after jet fuel prices fell to a two-year low.",
        "The cloud software vendor raised full-year profit guidance following record enterprise renewals.",
        "Venture capital firms invested eighty million dollars in a logistics automation startup.",
        "Automakers reported stronger quarterly operating margins despite higher steel tariffs.",
        "The pharmaceutical company filed for an initial public offering on the New York Stock Exchange.",
        "Consumer electronics exports dipped three percent amid weaker European holiday demand.",
        "Board members appointed the chief operating officer as interim chief executive effective Monday.",
        "Mortgage lenders cut fixed thirty-year borrowing rates after bond yields declined.",
        "Grocery chains expanded private-label brands to protect margins from rising wholesale costs.",
    ],
    " science": [
        "Astronomers detect water vapor in the atmosphere of a distant rocky exoplanet.",
        "CRISPR gene editing successfully corrects a rare inherited blood disorder in laboratory mice.",
        "Physicists cool rubidium atoms near absolute zero to observe quantum superfluidity.",
        "A deep-sea rover discovers hydrothermal vents teeming with previously unknown microbes.",
        "New lithium-sulfur battery chemistry doubles energy density in university laboratory trials.",
        "Geologists date ancient volcanic ash layers to refine the evolutionary timeline of early mammals.",
        "Neuroscientists map synaptic plasticity changes during deep slow-wave sleep cycles.",
        "Particle collider detectors measure a rare decay channel of the Higgs boson.",
        "Biochemists engineer an enzyme that breaks down polyethylene plastic within hours.",
        "Satellite radar reveals vast liquid aquifers buried beneath Antarctic ice sheets.",
        "Botanists uncover how desert succulents open stomata exclusively at night to conserve water.",
        "Mathematicians prove a sharper upper bound on prime gaps using analytic sieve methods.",
    ],
}

TEST_4WAY: Dict[str, List[str]] = {
    " world": [
        "Coalition leaders in Berlin reach a compromise budget after three nights of parliamentary debate.",
        "Relief convoys cross the southern mountain pass to deliver medical supplies to isolated villages.",
        "The Canadian prime minister meets Southeast Asian leaders in Singapore to expand diplomatic ties.",
        "Electoral officials in Warsaw report record turnout in nationwide municipal elections.",
        "Foreign secretaries issue a joint communique urging restraint along the contested maritime strait.",
        "Refugee agencies appeal for winter shelter funding across eastern Mediterranean camps.",
        "The Chilean senate approves a sweeping constitutional amendment governing regional water rights.",
        "Heads of state arrive in Nairobi for a three-day summit on cross-border rail infrastructure.",
        "Municipal leaders in Lisbon unveil a coastal flood barrier plan backed by national grants.",
        "Security councils in Vienna hold emergency consultations on nuclear inspection protocols.",
        "Peace talks resume in Doha with delegations proposing a phased humanitarian corridor.",
        "Voters in Scotland cast ballots on local council seats amid debate over public transit funding.",
        "The Australian foreign ministry opens a new consulate in Suva to strengthen Pacific diplomacy.",
        "Humanitarian monitors inspect border crossings following the reopening of regional trade roads.",
        "National lawmakers in Seoul pass updated maritime rescue agreements with neighboring coast guards.",
        "Mayors from twenty capital cities pledge coordinated urban heat emergency plans in Paris.",
        "The Kenyan parliament debates a bilateral agricultural customs framework with Tanzania.",
        "International election observers certify polling procedures across twelve highland provinces.",
        "Defense ministers from Baltic states coordinate joint airspace surveillance exercises.",
        "Diplomats in Geneva finalize an international treaty governing deep-ocean cable protection.",
    ],
    " sports": [
        "The midfielder volleyed home a rebound to level the Champions League semifinal.",
        "Her clutch three-pointer from the corner silenced the road crowd in overtime.",
        "The relay squad passed the baton cleanly to win the 4x100 final by a stride.",
        "He saved three match points on clay before breaking serve to reach the final.",
        "A ninety-yard punt return swung momentum early in the conference championship game.",
        "The batter crushed a grand slam over the left-field wall in the bottom of the eighth.",
        "The downhill skier carved cleanly through icy gates to win by half a second.",
        "Two rapid power-play goals lifted the home side to a decisive playoff series clinch.",
        "The swimmer touched the wall first in the butterfly final with a blazing flip turn.",
        "A full-court press forced three consecutive turnovers during the closing minute.",
        "The gymnast nailed a triple-twisting dismount without taking a single step.",
        "The underdog wrestler scored a last-second takedown to capture the national crown.",
        "The fast bowler took five wickets in a devastating morning spell before lunch.",
        "An injury-time header off a corner kick rescued a vital point away from home.",
        "The pitcher tossed a complete-game two-hitter with eleven strikeouts.",
        "She cleared two meters on her final high-jump attempt to clinch the gold medal.",
        "The rugby captain powered across the try line through two tacklers.",
        "The Formula One driver overtook on the outside of turn four after a late pit stop.",
        "Their doubles pair dominated at the net to sweep the tournament without dropping a set.",
        "The kicker drilled a fifty-six-yard field goal as the stadium clock expired.",
    ],
    " business": [
        "Commercial banks posted stronger quarterly earnings as corporate lending rebounded sharply.",
        "The chipmaker announced a four-billion-dollar share buyback program following record cash flow.",
        "Crude oil futures dropped three percent after major exporters raised monthly production quotas.",
        "A private equity consortium agreed to acquire the regional freight rail operator for six billion.",
        "Small business hiring accelerated in April despite tighter commercial credit conditions.",
        "The streaming platform beat subscriber estimates after launching an ad-supported pricing tier.",
        "Steel manufacturers warned that higher port fees could squeeze third-quarter profit margins.",
        "Global shipping container rates stabilized as new cargo vessels entered transpacific routes.",
        "The insurance group raised its annual dividend by eight percent on lower catastrophe claims.",
        "Retail analysts lowered holiday sales projections after consumer confidence softened in October.",
        "The electric vehicle maker secured a five-year lithium supply contract with an Australian miner.",
        "Institutional investors poured two billion dollars into short-term treasury funds this week.",
        "The telecom carrier completed its debt refinancing ahead of next year's spectrum auction.",
        "Department store sales fell four percent as shoppers shifted spending toward discount outlets.",
        "A fintech payments processor reported thirty percent transaction volume growth across Latin America.",
        "Regulators approved the merger of two regional pharmacy chains subject to store divestitures.",
        "Coffee commodity prices surged to a decade high after frost damaged Brazilian harvest forecasts.",
        "The aerospace contractor booked twelve billion in commercial jet orders at the Farnborough show.",
        "Warehouse robotics spending doubled as distributors sought to lower fulfillment labor costs.",
        "The software giant's stock jumped six percent in after-hours trading on strong cloud bookings.",
    ],
    " science": [
        "Telescope spectroscopy confirms methane plumes rising from the surface of Mars.",
        "Immunologists develop a broad-spectrum vaccine targeting conserved influenza proteins.",
        "Superconducting qubits maintain coherence past one millisecond inside a new cryostat.",
        "Marine biologists track bioluminescent squid migrating vertically through ocean layers at dusk.",
        "Graphene oxide membranes filter salt ions from seawater with minimal pressure loss.",
        "Seismographs detect subtle magma movement five kilometers beneath the volcanic caldera.",
        "Cell biologists observe mitochondria fusing rapidly in response to metabolic stress.",
        "Laser interferometers capture gravitational ripples from two colliding neutron stars.",
        "Synthetic chemists assemble a novel catalyst that converts carbon dioxide into methanol.",
        "Climate researchers analyze trapped air bubbles in ancient Greenland ice cores.",
        "Microbiologists identify gut bacteria that synthesize essential B vitamins.",
        "Optics engineers demonstrate lossless light routing inside silicon photonic crystals.",
        "Paleontologists unearth a feathered dinosaur fossil preserving original pigment structures.",
        "Virologists sequence the complete RNA genome of a newly discovered tropical pathogen.",
        "Solid-state physicists observe room-temperature magnetism in two-dimensional crystal sheets.",
        "Oceanographers measure deep abyssal currents accelerating near the Southern Ocean.",
        "Geneticists trace ancient wheat domestication to wild grasses in the Fertile Crescent.",
        "Plasma physicists sustain a stable magnetic fusion discharge for forty consecutive seconds.",
        "Ecologists document rapid coral larval recovery on sheltered volcanic reefs.",
        "Chemists visualize single-molecule bond breaking using ultrafast electron diffraction.",
    ],
}


def fmt_4way(text: str) -> str:
    return f"Headline: {text}\nCategory:"


# ==============================================================================
# 2. Part C3 Dataset: Zero-Label Instruct-Base Behavioral Transplant (Factual Q&A)
#    24 Unlabeled Q&A prompts for extracting Delta_A = mean(h_Instruct - h_Base)
#    20 Disjoint Held-Out Factual Q&A prompts with ground-truth short answers
# ==============================================================================

QA_UNLABELED_CALIB: List[str] = [
    "Question: What is the capital of Germany?\nAnswer:",
    "Question: How many continents are on Earth?\nAnswer:",
    "Question: What planet is closest to the Sun?\nAnswer:",
    "Question: Who wrote Romeo and Juliet?\nAnswer:",
    "Question: What gas do plants absorb during photosynthesis?\nAnswer:",
    "Question: What is the freezing point of water in Celsius?\nAnswer:",
    "Question: Which ocean lies between Africa and Australia?\nAnswer:",
    "Question: How many sides does a hexagon have?\nAnswer:",
    "Question: What is the chemical symbol for gold?\nAnswer:",
    "Question: In which country are the pyramids of Giza located?\nAnswer:",
    "Question: What is the largest mammal on Earth?\nAnswer:",
    "Question: Who painted the Mona Lisa?\nAnswer:",
    "Question: What instrument has eighty-eight keys?\nAnswer:",
    "Question: Which metal is liquid at room temperature?\nAnswer:",
    "Question: How many hours are in a single day?\nAnswer:",
    "Question: What is the capital of Japan?\nAnswer:",
    "Question: What organ pumps blood through the human body?\nAnswer:",
    "Question: Which planet is known as the Red Planet?\nAnswer:",
    "Question: What is the square root of eighty-one?\nAnswer:",
    "Question: What language is spoken in Brazil?\nAnswer:",
    "Question: Who developed the theory of general relativity?\nAnswer:",
    "Question: What is the hardest natural mineral?\nAnswer:",
    "Question: How many legs does a spider have?\nAnswer:",
    "Question: What currency is used in the United Kingdom?\nAnswer:",
]

QA_TEST_PAIRS: List[Tuple[str, str]] = [
    ("Question: What is the capital of France?\nAnswer:", " Paris"),
    ("Question: What is the capital of Italy?\nAnswer:", " Rome"),
    ("Question: What is the capital of Spain?\nAnswer:", " Madrid"),
    ("Question: What is the capital of Canada?\nAnswer:", " Ottawa"),
    ("Question: What is the capital of Australia?\nAnswer:", " Canberra"),
    ("Question: What is the chemical symbol for water?\nAnswer:", " H2O"),
    ("Question: What is the chemical symbol for oxygen?\nAnswer:", " O"),
    ("Question: What is the chemical symbol for iron?\nAnswer:", " Fe"),
    ("Question: How many days are in a week?\nAnswer:", " 7"),
    ("Question: How many months are in a year?\nAnswer:", " 12"),
    ("Question: What is the largest planet in the solar system?\nAnswer:", " Jupiter"),
    ("Question: What star is at the center of our solar system?\nAnswer:", " The Sun"),
    ("Question: What is the boiling point of water in Celsius?\nAnswer:", " 100"),
    ("Question: What is the largest ocean on Earth?\nAnswer:", " Pacific"),
    ("Question: What is the capital of Egypt?\nAnswer:", " Cairo"),
    ("Question: What is the capital of Russia?\nAnswer:", " Moscow"),
    ("Question: What is the capital of China?\nAnswer:", " Beijing"),
    ("Question: How many minutes are in an hour?\nAnswer:", " 60"),
    ("Question: What is the square root of sixty-four?\nAnswer:", " 8"),
    ("Question: What color do you get by mixing blue and yellow?\nAnswer:", " Green"),
]


# ==============================================================================
# 3. Multi-Class Evaluation & Multi-Class Ridge (Closed-Form, 0 Gradients!)
# ==============================================================================

def evaluate_4way(sandbox: TTLSandbox, test_dict: Dict[str, List[str]]) -> dict:
    tok = sandbox.tokenizer
    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in CLASSES]

    correct_4way = 0
    correct_top1 = 0
    per_class = {c.strip(): 0 for c in CLASSES}
    total = 0

    for c_idx, c_str in enumerate(CLASSES):
        for text in test_dict[c_str]:
            logits = sandbox.next_token_logits(fmt_4way(text))
            cls_logits = [float(logits[tid].item()) for tid in cls_ids]
            pred_4way = int(np.argmax(cls_logits))
            pred_top1 = int(torch.argmax(logits).item())

            if pred_4way == c_idx:
                correct_4way += 1
                per_class[c_str.strip()] += 1
            if pred_top1 == cls_ids[c_idx]:
                correct_top1 += 1
            total += 1

    per_class_pct = {k: round(100.0 * v / len(test_dict[" " + k]), 1) for k, v in per_class.items()}
    return {
        "acc_4way": round(100.0 * correct_4way / total, 1),
        "acc_top1": round(100.0 * correct_top1 / total, 1),
        "per_class": per_class_pct,
    }


def fit_multiclass_ridge(X: np.ndarray, y: np.ndarray, num_classes: int, reg: float = 15.0) -> np.ndarray:
    """
    Closed-form multi-class ridge readout W in R^{d x K} (ZERO gradients!).
    Returns column-normalized class directions W (d, K).
    """
    N, d = X.shape
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    Y = np.zeros((N, num_classes), dtype=np.float64)
    for i, yi in enumerate(y):
        Y[i, yi] = 1.0
    Y -= Y.mean(axis=0, keepdims=True)

    # Dual ridge when N < d: W = Xc^T (Xc Xc^T + reg I)^{-1} Y
    K_mat = Xc @ Xc.T + reg * np.eye(N)
    W = Xc.T @ np.linalg.solve(K_mat, Y)  # (d, K)
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)
    return W.astype(np.float32)


def build_multiclass_diff_kv_circuit(
    recipient: TTLSandbox,
    W_B_transplanted: np.ndarray,     # (d_B, K) translated from Donor A (0 labels on B!)
    X_task_unlabeled_B: np.ndarray,   # (N_u, d_B) unlabeled task prompt activations
    X_neu_B: np.ndarray,              # (M, d_B) neutral English activations
    unlabeled_prompts: Sequence[str],
    class_tokens: Sequence[str],
    target_mode_logit: float = 10.5,
    target_cls_logit: float = 7.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compile a K-class Differential KV Circuit into (2K + 1) quiet MLP neurons
    (9 neurons for K=4) using ZERO gradients and ZERO labels on Recipient B!

      Neuron 0 (j_mode): C(x) -> lifts the K class tokens to Top-1 & cancels unlabeled prior bias
      Neurons 2c+1, 2c+2 (for c=0..K-1):
        z_{c+} = C(x) + S_c(x) -> +a_cls * v_c
        z_{c-} = C(x) - S_c(x) -> -a_cls * v_c
      Total sum on task prompts:  ≈ 2 * a_cls * sum_c S_c(x) * v_c  (C(x) cancels identically!)
      Total sum on neutral text:  ≈ 0.000000 (all 9 neurons <= -5.5 -> zero forgetting!)
    """
    K = len(class_tokens)
    tok = recipient.tokenizer
    cls_ids = [tok.encode(c, add_special_tokens=False)[0] for c in class_tokens]

    # 1. Context Gate C(x)
    w_ctx, _ = ridge_discriminant(X_task_unlabeled_B, X_neu_B, reg=5.0)
    ctx_task = X_task_unlabeled_B @ w_ctx
    ctx_neu = X_neu_B @ w_ctx
    neu_hi = float(np.percentile(ctx_neu, 99.5))
    tau_ctx = neu_hi + 0.35 * (float(ctx_task.min()) - neu_hi)
    ctx_gap = max(float(ctx_task.mean()) - tau_ctx, 1e-4)

    # 2. Orthogonalize each class direction against w_ctx; center & normalize purely on UNLABELED prompts!
    W_skill = np.zeros_like(W_B_transplanted)
    taus = np.zeros(K, dtype=np.float32)
    scales = np.zeros(K, dtype=np.float32)
    for c in range(K):
        wc = W_B_transplanted[:, c]
        wc = wc - np.dot(wc, w_ctx) * w_ctx
        wc = wc / (np.linalg.norm(wc) + 1e-8)
        proj = X_task_unlabeled_B @ wc
        W_skill[:, c] = wc
        taus[c] = float(np.mean(proj))
        scales[c] = max(float(np.std(proj)), 1e-4)

    # 3. Calibrate beta_ctx so ALL (2K + 1) neurons stay <= -5.5 on neutral English!
    beta_ctx = 4.5 / ctx_gap
    for _ in range(30):
        k_mode = beta_ctx * w_ctx
        b_mode = -beta_ctx * tau_ctx
        max_neu = float((X_neu_B @ k_mode + b_mode).max())
        ks = [k_mode]
        bs = [b_mode]
        for c in range(K):
            s_vec = (1.0 / scales[c]) * W_skill[:, c]
            s_bias = -(1.0 / scales[c]) * taus[c]
            kp, bp = k_mode + s_vec, b_mode + s_bias
            km, bm = k_mode - s_vec, b_mode - s_bias
            max_neu = max(max_neu, float((X_neu_B @ kp + bp).max()), float((X_neu_B @ km + bm).max()))
            ks.extend([kp, km])
            bs.extend([bp, bm])
        if max_neu <= -5.5:
            break
        beta_ctx *= 1.25

    mean_c_task = float((X_task_unlabeled_B @ k_mode + b_mode).mean())

    # 4. Exact LayerNorm-aware unembedding directions for this recipient's architecture!
    W_lm = recipient.get_lm_head_weight().cpu().numpy()   # (vocab, d)
    g = recipient.get_final_norm_weight().cpu().numpy()   # (d,)
    W_lm_mean = W_lm.mean(axis=0)

    def make_u(vec: np.ndarray) -> np.ndarray:
        v = g * vec
        v = v - v.mean()
        return v / (np.linalg.norm(v) + 1e-8)

    v_raw = np.stack([make_u(W_lm[cid] - W_lm_mean) for cid in cls_ids], axis=0)  # (K, d)
    v_mode = v_raw.mean(axis=0)
    v_mode = v_mode / (np.linalg.norm(v_mode) + 1e-8)

    # Relative class output directions (mean-centered across the K classes so adding v_c pushes class c above the other K-1!)
    v_cls = np.zeros_like(v_raw)
    v_raw_mean = v_raw.mean(axis=0, keepdims=True)
    for c in range(K):
        vc = v_raw[c] - v_raw_mean[0]
        v_cls[c] = vc / (np.linalg.norm(vc) + 1e-8)

    # 5. Purely analytical scale calibration using THIS recipient's measured pre-final-norm std!
    sigma_h = recipient.measure_final_residual_std(unlabeled_prompts[:10])
    mode_gain = float(np.mean([(v_mode * g) @ (W_lm[cid] - W_lm_mean) for cid in cls_ids]))
    cls_gain = float(np.mean([(v_cls[c] * g) @ (W_lm[cls_ids[c]] - W_lm_mean) for c in range(K)]))

    mode_norm = float(np.clip(target_mode_logit * sigma_h / max(mode_gain, 0.3), 15.0, 160.0))
    cls_norm = float(np.clip(target_cls_logit * sigma_h / max(cls_gain, 0.3), 10.0, 120.0))

    # Measure UNLABELED mean class logit priors on 16 unlabeled prompts to remove token-frequency bias!
    prior_logits = np.zeros(K, dtype=np.float64)
    for p in unlabeled_prompts[:16]:
        lg = recipient.next_token_logits(p)
        for c, cid in enumerate(cls_ids):
            prior_logits[c] += float(lg[cid].item())
    prior_logits /= min(16, len(unlabeled_prompts))
    prior_centered = prior_logits - prior_logits.mean()

    # Cancel constant unlabeled token-frequency bias inside v_mode!
    v_mode_bal = mode_norm * v_mode
    for c in range(K):
        shift_c = float(np.clip(prior_centered[c] * sigma_h / max(cls_gain, 0.3), -35.0, 35.0))
        v_mode_bal = v_mode_bal - shift_c * v_cls[c]

    a_cls = cls_norm / 2.0  # because GELU(C + S_c) - GELU(C - S_c) ≈ 2 * S_c
    vs = [v_mode_bal / max(mean_c_task, 1.0)]
    for c in range(K):
        vs.append(a_cls * v_cls[c])
        vs.append(-a_cls * v_cls[c])

    return (
        np.stack(ks, axis=0).astype(np.float32),
        np.array(bs, dtype=np.float32),
        np.stack(vs, axis=0).astype(np.float32),
        {
            "sigma_h": round(sigma_h, 3),
            "max_neu_z": round(max_neu, 2),
            "mean_c_task": round(mean_c_task, 2),
            "mode_norm": round(mode_norm, 2),
            "cls_norm": round(cls_norm, 2),
        },
    )


# ==============================================================================
# 4. Part C2: Fair Well-Tuned LoRA Baseline on GPT-2 (Rank-8 on Layers 10 & 11 MLPs)
# ==============================================================================

class LoRAConv1D(nn.Module):
    """Exact rank-r LoRA wrapper around HuggingFace GPT-2 Conv1D."""
    def __init__(self, base_layer: nn.Module, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_features, out_features = base_layer.weight.shape
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.randn(in_features, r) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


def run_lora_4way_baseline(
    model_name: str,
    tokenizer,
    rank: int = 8,
    epochs: int = 10,
    lr: float = 3e-4,
) -> dict:
    """
    Fair, well-tuned Rank-8 LoRA baseline on GPT-2 (Layers 10 & 11 MLPs: c_fc & c_proj),
    trained with AdamW + cosine decay on the 48 labeled 4-way calibration headlines.
    """
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)

    # Inject LoRA adapters into Layers 10 & 11 MLPs
    for l in [10, 11]:
        mlp = model.transformer.h[l].mlp
        mlp.c_fc = LoRAConv1D(mlp.c_fc, r=rank, alpha=2.0 * rank)
        mlp.c_proj = LoRAConv1D(mlp.c_proj, r=rank, alpha=2.0 * rank)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    total_params = sum(p.numel() for p in model.parameters())

    cls_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in CLASSES]
    train_items = []
    for c_idx, c_str in enumerate(CLASSES):
        for text in CALIB_4WAY[c_str]:
            train_items.append((fmt_4way(text), cls_ids[c_idx]))

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_items)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    model.train()
    rng = np.random.default_rng(42)
    t0 = time.time()
    backward_passes = 0
    for _ep in range(epochs):
        order = rng.permutation(len(train_items))
        for idx in order:
            prompt, target_id = train_items[idx]
            optimizer.zero_grad()
            enc = tokenizer(prompt, return_tensors="pt")
            logits = model(**enc).logits[0, -1, :]
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_id]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            backward_passes += 1
    train_time = time.time() - t0

    model.eval()
    eval_sb = copy.copy(TTLSandbox.__new__(TTLSandbox))
    eval_sb.model = model
    eval_sb.tokenizer = tokenizer
    eval_sb.device = "cpu"
    eval_sb.stats = SandboxStats(total_params=total_params)

    res_4way = evaluate_4way(eval_sb, TEST_4WAY)
    ppl = eval_sb.compute_perplexity(NEUTRAL_TEST)
    return {
        "eval": res_4way,
        "neutral_ppl": round(ppl, 4),
        "backward_passes": backward_passes,
        "trainable_params": trainable_count,
        "pct_weights": round(100.0 * trainable_count / total_params, 4),
        "train_time_s": round(train_time, 1),
    }


# ==============================================================================
# 5. Part C3 Helper: Factual Q&A Evaluation (Log-Prob of Answer + Greedy EM)
# ==============================================================================

def evaluate_qa(sandbox: TTLSandbox, qa_pairs: Sequence[Tuple[str, str]], show_samples: int = 0) -> dict:
    """
    Evaluate factual Q&A quality on 20 unseen questions:
      - mean_ans_logp: average first-token log-probability of the exact correct answer token
      - top1_first_tok_acc: % of questions where the #1 predicted next token matches the answer's first token
      - greedy_em: % of 12-token greedy generations containing the ground-truth answer (case-insensitive)
    """
    tok = sandbox.tokenizer
    logps = []
    top1_hits = 0
    em_hits = 0
    samples = []

    for i, (prompt, ans) in enumerate(qa_pairs):
        ans_id = tok.encode(ans, add_special_tokens=False)[0]
        logits = sandbox.next_token_logits(prompt)
        log_probs = F.log_softmax(logits, dim=-1)
        logps.append(float(log_probs[ans_id].item()))
        if int(torch.argmax(logits).item()) == ans_id:
            top1_hits += 1

        gen = sandbox.generate_greedy(prompt, max_new_tokens=10)
        first_line = gen.split("\n")[0].strip()
        if ans.strip().lower() in first_line.lower():
            em_hits += 1
        if i < show_samples:
            samples.append((prompt.split("\n")[0], ans.strip(), first_line))

    n = len(qa_pairs)
    return {
        "mean_ans_logp": round(float(np.mean(logps)), 3),
        "top1_first_tok_acc": round(100.0 * top1_hits / n, 1),
        "greedy_em_acc": round(100.0 * em_hits / n, 1),
        "samples": samples,
    }


# ==============================================================================
# 6. Main Execution
# ==============================================================================

def main():
    t_start = time.time()
    donor_inst_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    donor_base_name = "HuggingFaceTB/SmolLM2-135M"
    gpt2_name = "openai-community/gpt2"
    pythia_name = "EleutherAI/pythia-160m"

    print("=" * 102)
    print("SMOKE TEST C: MULTI-DIMENSIONAL (4-CLASS) + 3-FAMILY + ZERO-LABEL MODEL-DIFF TRANSPLANT + LoRA")
    print("=" * 102)

    donor = TTLSandbox(donor_inst_name)
    gpt2 = TTLSandbox(gpt2_name)
    pythia = TTLSandbox(pythia_name)

    for name, sb in [("SmolLM2-Instruct", donor), ("GPT-2", gpt2), ("Pythia-160M", pythia)]:
        print(f"Loaded {name:<18} | arch={sb.arch_family:<8} | params={sb.stats.total_params:>11,} | "
              f"layers={sb.num_layers:2d} | d={sb.hidden_size}")
        try:
            with sb._no_backprop_guard():
                torch.tensor([1.0], requires_grad=True).backward()
            raise AssertionError("Guard failed!")
        except GradientForbiddenError:
            pass
    print("[Sandbox Guard] Verified: .backward() physically BLOCKED on all 3 model families.\n")

    # --------------------------------------------------------------------------
    # PART C1: 4-Class Multi-Dimensional Subspace Transplant across 3 Families
    # --------------------------------------------------------------------------
    print("==========================================================================")
    print("PART C1: 4-CLASS SUBSPACE TRANSPLANT (SmolLM2 Llama d=576 -> GPT-2 & Pythia)")
    print("         ZERO gradients | ZERO task labels ever shown to GPT-2 or Pythia!")
    print("==========================================================================")

    donor_4way = evaluate_4way(donor, TEST_4WAY)
    gpt2_base_4way = evaluate_4way(gpt2, TEST_4WAY)
    gpt2_base_ppl = gpt2.compute_perplexity(NEUTRAL_TEST)
    pythia_base_4way = evaluate_4way(pythia, TEST_4WAY)
    pythia_base_ppl = pythia.compute_perplexity(NEUTRAL_TEST)

    print(f"Donor  SmolLM2-135M (d=576) | 4-Way={donor_4way['acc_4way']:5.1f}% Top1={donor_4way['acc_top1']:5.1f}% | {donor_4way['per_class']}")
    print(f"Base   GPT-2        (d=768) | 4-Way={gpt2_base_4way['acc_4way']:5.1f}% Top1={gpt2_base_4way['acc_top1']:5.1f}% | PPL={gpt2_base_ppl:.3f}")
    print(f"Base   Pythia-160M  (d=768) | 4-Way={pythia_base_4way['acc_4way']:5.1f}% Top1={pythia_base_4way['acc_top1']:5.1f}% | PPL={pythia_base_ppl:.3f}")

    # Collect Donor A activations on 100 generic anchors + 48 unlabeled 4-way prompts
    donor_layer = 27  # Previously discovered unsupervised twin layer for 12-layer recipients
    unlabeled_4way_prompts = [fmt_4way(t) for c in CLASSES for t in CALIB_4WAY[c]]
    y_calib_donor_only = np.array([c_idx for c_idx, c in enumerate(CLASSES) for _ in CALIB_4WAY[c]])

    H_A_gen = donor.collect_mlp_inputs(GENERIC_UNLABELED_ANCHORS, [donor_layer], position="last")[donor_layer]
    H_A_4w = donor.collect_mlp_inputs(unlabeled_4way_prompts, [donor_layer], position="last")[donor_layer]
    H_A_all = np.vstack([H_A_gen, H_A_4w])

    # Extract 4-class subspace W_A in R^{576 x 4} inside Donor A ONLY (0 gradients!)
    W_A_4way = fit_multiclass_ridge(H_A_4w, y_calib_donor_only, num_classes=4, reg=15.0)
    print(f"\n[Donor A] Extracted 4-class subspace W_A shape={W_A_4way.shape} inside SmolLM2 Layer {donor_layer}.")

    c1_results = {}
    for rec_label, rec_sb, base_ppl in [("gpt2", gpt2, gpt2_base_ppl), ("pythia", pythia, pythia_base_ppl)]:
        print(f"\n--- Transplanting 4-Class Subspace: SmolLM2 (Llama, d=576) -> {rec_sb.model_name} ({rec_sb.arch_family}, d=768) ---")
        rec_layer = rec_sb.num_layers - 1

        H_B_gen = rec_sb.collect_mlp_inputs(GENERIC_UNLABELED_ANCHORS, [rec_layer], position="last")[rec_layer]
        H_B_4w = rec_sb.collect_mlp_inputs(unlabeled_4way_prompts, [rec_layer], position="last")[rec_layer]
        H_B_all = np.vstack([H_B_gen, H_B_4w])

        # Unsupervised cross-architecture translator M in R^{768 x 576} (0 labels, 0 gradients!)
        M_B2A, reg_u, cv_cos, cv_r2 = fit_cross_arch_translator(H_B_all, H_A_all)
        print(f"  [Unsup Align] SmolLM2 L{donor_layer} <-> {rec_label} L{rec_layer}: CV cos={cv_cos:.4f}, R^2={cv_r2:.4f} (reg={reg_u})")

        # Pullback 4-class subspace: W_B = M @ W_A in R^{768 x 4} (ZERO labels seen by recipient!)
        W_B_trans = M_B2A @ W_A_4way
        W_B_trans = W_B_trans / (np.linalg.norm(W_B_trans, axis=0, keepdims=True) + 1e-8)

        # Diagnostic ONLY: compare against recipient's true supervised oracle subspace
        W_B_oracle = fit_multiclass_ridge(H_B_4w, y_calib_donor_only, num_classes=4, reg=15.0)
        per_cls_cos = [round(float(np.dot(W_B_trans[:, c], W_B_oracle[:, c])), 4) for c in range(4)]
        print(f"  [Subspace Geometry] Per-class cosine vs true {rec_label} oracle (random ≈ 0.00): "
              f"{dict(zip([c.strip() for c in CLASSES], per_cls_cos))} (mean={np.mean(per_cls_cos):+.4f})")

        # Find 9 quietest MLP neurons (2*4 + 1 = 9 neurons)
        X_neu_B = rec_sb.collect_mlp_inputs(NEUTRAL_CALIB, [rec_layer], position="all")[rec_layer]
        quiet_9, _ = rec_sb.find_quiet_mlp_units(NEUTRAL_CALIB, rec_layer, k=9)

        # (a) Random 4-class subspace control
        rng = np.random.default_rng(123)
        W_rand = rng.standard_normal(W_B_trans.shape).astype(np.float32)
        W_rand /= np.linalg.norm(W_rand, axis=0, keepdims=True)

        rec_out = {"cv_cos": round(cv_cos, 4), "cv_r2": round(cv_r2, 4), "per_class_cos": per_cls_cos}
        for mode_name, W_use in [
            ("random_control", W_rand),
            ("ttl_cross_arch", W_B_trans),
            ("ttl_same_model_oracle", W_B_oracle),
        ]:
            rec_sb.restore_snapshot("base")
            ks, bs, vs, diag = build_multiclass_diff_kv_circuit(
                rec_sb, W_use, H_B_4w, X_neu_B, unlabeled_4way_prompts, CLASSES,
                target_mode_logit=10.5, target_cls_logit=7.0,
            )
            edit_rec = rec_sb.apply_mlp_kv_patch(
                rec_layer, quiet_9, ks, bs, vs, description=f"{rec_label} 4-way {mode_name}"
            )
            ev = evaluate_4way(rec_sb, TEST_4WAY)
            ppl = rec_sb.compute_perplexity(NEUTRAL_TEST)
            print(f"  {mode_name:<22} | 4-Way={ev['acc_4way']:5.1f}% Top1(50k)={ev['acc_top1']:5.1f}% | "
                  f"PPL={ppl:.3f} ({ppl - base_ppl:+.3f}) | weights={edit_rec.weights_touched:,} ({rec_sb.stats.pct_weights_touched:.5f}%)")
            rec_out[mode_name] = {
                "eval": ev,
                "neutral_ppl": round(ppl, 4),
                "ppl_delta": round(ppl - base_ppl, 4),
                "weights_touched": edit_rec.weights_touched,
                "pct_weights": round(rec_sb.stats.pct_weights_touched, 5),
                "diag": diag,
            }
        c1_results[rec_label] = rec_out

    # --------------------------------------------------------------------------
    # PART C2: Fair Well-Tuned Rank-8 LoRA Baseline on GPT-2
    # --------------------------------------------------------------------------
    print("\n==========================================================================")
    print("PART C2: FAIR WELL-TUNED LoRA BASELINE ON GPT-2 (Rank-8, L10-11 MLPs, 48 labels)")
    print("==========================================================================")
    lora_res = run_lora_4way_baseline(gpt2_name, gpt2.tokenizer, rank=8, epochs=10, lr=3e-4)
    lora_ppl_delta = round(lora_res["neutral_ppl"] - gpt2_base_ppl, 4)
    print(f"  LoRA (r=8, 48 labels)  | 4-Way={lora_res['eval']['acc_4way']:5.1f}% Top1(50k)={lora_res['eval']['acc_top1']:5.1f}% | "
          f"PPL={lora_res['neutral_ppl']:.3f} ({lora_ppl_delta:+.3f}) | backprop={lora_res['backward_passes']} | "
          f"weights={lora_res['trainable_params']:,} ({lora_res['pct_weights']:.4f}%) | time={lora_res['train_time_s']}s")

    # --------------------------------------------------------------------------
    # PART C3: True Zero-Label Model-Diff Transplant (SmolLM2-Instruct - Base -> GPT-2)
    # --------------------------------------------------------------------------
    print("\n==========================================================================")
    print("PART C3: ZERO-LABEL MODEL-DIFF TRANSPLANT (SmolLM2-Instruct - SmolLM2-Base -> GPT-2)")
    print("         ZERO task labels ANYWHERE — pure post-training delta translated 576 -> 768!")
    print("==========================================================================")
    donor_base = TTLSandbox(donor_base_name)
    gpt2.restore_snapshot("base")

    # Measure Donor Instruct vs Base vs GPT-2 Base on 20 unseen factual Q&A prompts
    qa_donor_base = evaluate_qa(donor_base, QA_TEST_PAIRS)
    qa_donor_inst = evaluate_qa(donor, QA_TEST_PAIRS)
    qa_gpt2_base = evaluate_qa(gpt2, QA_TEST_PAIRS, show_samples=5)
    print(f"  Donor SmolLM2-Base     | Mean Ans LogP={qa_donor_base['mean_ans_logp']:6.3f} | Top1={qa_donor_base['top1_first_tok_acc']:5.1f}% | Greedy EM={qa_donor_base['greedy_em_acc']:5.1f}%")
    print(f"  Donor SmolLM2-Instruct | Mean Ans LogP={qa_donor_inst['mean_ans_logp']:6.3f} | Top1={qa_donor_inst['top1_first_tok_acc']:5.1f}% | Greedy EM={qa_donor_inst['greedy_em_acc']:5.1f}%")
    print(f"  Base  GPT-2 (Untouched)| Mean Ans LogP={qa_gpt2_base['mean_ans_logp']:6.3f} | Top1={qa_gpt2_base['top1_first_tok_acc']:5.1f}% | Greedy EM={qa_gpt2_base['greedy_em_acc']:5.1f}% | PPL={gpt2_base_ppl:.3f}")

    # Extract pure behavioral shift Delta_A = mean(h_Instruct - h_Base) on 24 UNLABELED Q&A prompts!
    H_inst_qa = donor.collect_mlp_inputs(QA_UNLABELED_CALIB, [donor_layer], position="last")[donor_layer]
    H_base_qa = donor_base.collect_mlp_inputs(QA_UNLABELED_CALIB, [donor_layer], position="last")[donor_layer]
    delta_A = (H_inst_qa - H_base_qa).mean(axis=0)  # (576,)
    delta_A_norm = float(np.linalg.norm(delta_A))

    # Build PUSHFORWARD translator M_{A->B} in R^{576 x 768}: (H_A_base - mu_A) @ M_A2B ≈ (H_B - mu_B)
    # Using SmolLM2-Base <-> GPT-2 on generic anchors + 24 unlabeled Q&A prompts (ZERO labels anywhere!)
    H_A_base_gen = donor_base.collect_mlp_inputs(GENERIC_UNLABELED_ANCHORS, [donor_layer], position="last")[donor_layer]
    H_B_gen_c3 = gpt2.collect_mlp_inputs(GENERIC_UNLABELED_ANCHORS, [11], position="last")[11]
    H_B_qa = gpt2.collect_mlp_inputs(QA_UNLABELED_CALIB, [11], position="last")[11]

    H_A_push = np.vstack([H_A_base_gen, H_base_qa])
    H_B_push = np.vstack([H_B_gen_c3, H_B_qa])
    # Note: fit_cross_arch_translator(X_src, Y_dst) solves X_src @ M ≈ Y_dst!
    M_A2B, reg_push, push_cos, push_r2 = fit_cross_arch_translator(H_A_push, H_B_push)
    print(f"  [Pushforward Align] SmolLM2-Base L{donor_layer} -> GPT-2 L11: CV cos={push_cos:.4f}, R^2={push_r2:.4f} (reg={reg_push})")

    # Pushforward Delta_B = M_{A->B}^T @ Delta_A in R^{768}
    delta_B_raw = M_A2B.T @ delta_A
    delta_B_dir = delta_B_raw / (np.linalg.norm(delta_B_raw) + 1e-8)

    # Context gate for "Question: ...\nAnswer:" using 1 quiet MLP neuron (1,537 weights = 0.00124% of GPT-2!)
    X_neu_gpt2 = gpt2.collect_mlp_inputs(NEUTRAL_CALIB, [11], position="all")[11]
    quiet_1, _ = gpt2.find_quiet_mlp_units(NEUTRAL_CALIB, 11, k=1)
    w_qa_ctx, _ = ridge_discriminant(H_B_qa, X_neu_gpt2, reg=5.0)
    ctx_qa = H_B_qa @ w_qa_ctx
    ctx_neu = X_neu_gpt2 @ w_qa_ctx
    tau_qa = float(np.percentile(ctx_neu, 99.5)) + 0.35 * (float(ctx_qa.min()) - float(np.percentile(ctx_neu, 99.5)))
    beta_qa = 4.0 / max(float(ctx_qa.mean()) - tau_qa, 1e-4)
    for _ in range(25):
        if float((X_neu_gpt2 @ (beta_qa * w_qa_ctx) - beta_qa * tau_qa).max()) <= -5.5:
            break
        beta_qa *= 1.25
    k_qa = (beta_qa * w_qa_ctx).astype(np.float32)
    b_qa = np.array([-beta_qa * tau_qa], dtype=np.float32)
    mean_c_qa = float((H_B_qa @ k_qa + b_qa[0]).mean())

    # Inject pushed-forward Instruct-Base delta at natural scaled norm (and compare vs norm-matched random delta!)
    sigma_qa = gpt2.measure_final_residual_std(QA_UNLABELED_CALIB[:8])
    inject_norm = float(np.clip(np.linalg.norm(delta_B_raw) * 1.5, 18.0, 45.0))
    rng_c3 = np.random.default_rng(7)
    rand_dir = rng_c3.standard_normal(gpt2.hidden_size).astype(np.float32)
    rand_dir /= np.linalg.norm(rand_dir)

    c3_results = {
        "pushforward_cv_cos": round(push_cos, 4),
        "pushforward_cv_r2": round(push_r2, 4),
        "delta_A_norm": round(delta_A_norm, 3),
        "delta_B_raw_norm": round(float(np.linalg.norm(delta_B_raw)), 3),
        "inject_norm": round(inject_norm, 2),
        "donor_base": qa_donor_base,
        "donor_instruct": qa_donor_inst,
        "gpt2_base": {**qa_gpt2_base, "neutral_ppl": round(gpt2_base_ppl, 4)},
    }

    for tag, vec_dir, show_n in [
        ("control_random_delta", rand_dir, 0),
        ("ttl_instruct_minus_base", delta_B_dir, 5),
    ]:
        gpt2.restore_snapshot("base")
        v_qa = (inject_norm / max(mean_c_qa, 1.0)) * vec_dir
        rec = gpt2.apply_mlp_kv_patch(
            11, quiet_1, k_qa[None, :], b_qa, v_qa[None, :], description=f"C3 {tag} (1 neuron)"
        )
        qa_ev = evaluate_qa(gpt2, QA_TEST_PAIRS, show_samples=show_n)
        ppl = gpt2.compute_perplexity(NEUTRAL_TEST)
        print(f"  {tag:<23}| Mean Ans LogP={qa_ev['mean_ans_logp']:6.3f} (Δ={qa_ev['mean_ans_logp'] - qa_gpt2_base['mean_ans_logp']:+.3f}) | "
              f"Top1={qa_ev['top1_first_tok_acc']:5.1f}% | Greedy EM={qa_ev['greedy_em_acc']:5.1f}% | "
              f"PPL={ppl:.3f} ({ppl - gpt2_base_ppl:+.3f}) | weights={rec.weights_touched:,} ({gpt2.stats.pct_weights_touched:.5f}%)")
        c3_results[tag] = {
            **qa_ev,
            "logp_delta": round(qa_ev["mean_ans_logp"] - qa_gpt2_base["mean_ans_logp"], 3),
            "neutral_ppl": round(ppl, 4),
            "ppl_delta": round(ppl - gpt2_base_ppl, 4),
            "weights_touched": rec.weights_touched,
            "pct_weights": round(gpt2.stats.pct_weights_touched, 5),
        }

    print("\n  [Sample Greedy Generations — Base GPT-2 vs. Zero-Label Instruct-Base Transplant (1 neuron)]")
    for (q, ans, g_base), (_, _, g_ttl) in zip(qa_gpt2_base["samples"], c3_results["ttl_instruct_minus_base"]["samples"]):
        print(f"    {q}  (Truth: {ans})")
        print(f"      Base GPT-2: {g_base!r}")
        print(f"      TTL  GPT-2: {g_ttl!r}")

    # --------------------------------------------------------------------------
    # Final Master Summary Table
    # --------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("MASTER SUMMARY — SMOKE TEST C (80 Unseen 4-Way Headlines + 20 Unseen Factual Q&A + 8 Unseen Neutral PPL)")
    print("=" * 108)
    print(f"{'Method':<40} | {'4-Way':>6} | {'Top1(50k)':>9} | {'PPL (Δ)':>14} | {'Rec Labels':>10} | {'Backprop':>8} | {'% Weights':>9}")
    print("-" * 108)
    print(f"{'Donor: SmolLM2-135M-Instruct (Llama 576)':<40} | {donor_4way['acc_4way']:5.1f}% | {donor_4way['acc_top1']:8.1f}% | {'(donor)':>14} | {'48 (donor)':>10} | {'0':>8} | {'0.00000%':>9}")
    print(f"{'Base:  GPT-2 (124M, d=768)':<40} | {gpt2_base_4way['acc_4way']:5.1f}% | {gpt2_base_4way['acc_top1']:8.1f}% | {gpt2_base_ppl:6.2f} (+0.00) | {'0':>10} | {'0':>8} | {'0.00000%':>9}")
    g_r = c1_results["gpt2"]["random_control"]
    g_t = c1_results["gpt2"]["ttl_cross_arch"]
    g_o = c1_results["gpt2"]["ttl_same_model_oracle"]
    print(f"{'GPT-2 Control: Random 4-Class Subspace':<40} | {g_r['eval']['acc_4way']:5.1f}% | {g_r['eval']['acc_top1']:8.1f}% | {g_r['neutral_ppl']:6.2f} ({g_r['ppl_delta']:+.2f}) | {'0':>10} | {'0':>8} | {g_r['pct_weights']:8.5f}%")
    print(f"{'GPT-2 TTL Cross-Arch (SmolLM2 -> GPT-2)':<40} | {g_t['eval']['acc_4way']:5.1f}% | {g_t['eval']['acc_top1']:8.1f}% | {g_t['neutral_ppl']:6.2f} ({g_t['ppl_delta']:+.2f}) | {'0':>10} | {'0':>8} | {g_t['pct_weights']:8.5f}%")
    print(f"{'GPT-2 TTL Same-Model Oracle (0-Grad)':<40} | {g_o['eval']['acc_4way']:5.1f}% | {g_o['eval']['acc_top1']:8.1f}% | {g_o['neutral_ppl']:6.2f} ({g_o['ppl_delta']:+.2f}) | {'48':>10} | {'0':>8} | {g_o['pct_weights']:8.5f}%")
    print(f"{'GPT-2 Well-Tuned LoRA (r=8, L10-11)':<40} | {lora_res['eval']['acc_4way']:5.1f}% | {lora_res['eval']['acc_top1']:8.1f}% | {lora_res['neutral_ppl']:6.2f} ({lora_ppl_delta:+.2f}) | {'48':>10} | {lora_res['backward_passes']:>8} | {lora_res['pct_weights']:8.4f}%")
    print("-" * 108)
    print(f"{'Base:  Pythia-160M (GPT-NeoX, d=768)':<40} | {pythia_base_4way['acc_4way']:5.1f}% | {pythia_base_4way['acc_top1']:8.1f}% | {pythia_base_ppl:6.2f} (+0.00) | {'0':>10} | {'0':>8} | {'0.00000%':>9}")
    p_r = c1_results["pythia"]["random_control"]
    p_t = c1_results["pythia"]["ttl_cross_arch"]
    p_o = c1_results["pythia"]["ttl_same_model_oracle"]
    print(f"{'Pythia Control: Random 4-Class Subspace':<40} | {p_r['eval']['acc_4way']:5.1f}% | {p_r['eval']['acc_top1']:8.1f}% | {p_r['neutral_ppl']:6.2f} ({p_r['ppl_delta']:+.2f}) | {'0':>10} | {'0':>8} | {p_r['pct_weights']:8.5f}%")
    print(f"{'Pythia TTL Cross-Arch (SmolLM2->Pythia)':<40} | {p_t['eval']['acc_4way']:5.1f}% | {p_t['eval']['acc_top1']:8.1f}% | {p_t['neutral_ppl']:6.2f} ({p_t['ppl_delta']:+.2f}) | {'0':>10} | {'0':>8} | {p_t['pct_weights']:8.5f}%")
    print(f"{'Pythia TTL Same-Model Oracle (0-Grad)':<40} | {p_o['eval']['acc_4way']:5.1f}% | {p_o['eval']['acc_top1']:8.1f}% | {p_o['neutral_ppl']:6.2f} ({p_o['ppl_delta']:+.2f}) | {'48':>10} | {'0':>8} | {p_o['pct_weights']:8.5f}%")
    print("=" * 108)
    wall_s = time.time() - t_start
    print(f"Total wall time: {wall_s:.1f}s")

    # Save complete persistent JSON results
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "smoke_test_c_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "experiment": "Smoke Test C — 4-Class 3-Family Cross-Arch Transplant + Well-Tuned LoRA + Zero-Label Instruct-Base Model Diff",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {
            "donor_instruct": donor_inst_name,
            "donor_base": donor_base_name,
            "recipient_1": gpt2_name,
            "recipient_2": pythia_name,
        },
        "part_c1_4way_3family": {
            "donor_smollm2": donor_4way,
            "gpt2_base": {"eval": gpt2_base_4way, "neutral_ppl": round(gpt2_base_ppl, 4)},
            "pythia_base": {"eval": pythia_base_4way, "neutral_ppl": round(pythia_base_ppl, 4)},
            "recipients": c1_results,
        },
        "part_c2_lora_baseline": {**lora_res, "ppl_delta": lora_ppl_delta},
        "part_c3_zero_label_model_diff": c3_results,
        "wall_time_s": round(wall_s, 1),
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved persistent results to {out_path}")


if __name__ == "__main__":
    main()
