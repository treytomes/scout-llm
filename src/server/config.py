import os
from pathlib import Path

#
# Training parameters
#

# This should be based on the corpus size.
MAX_STEPS        = 300

# Short warmup for additive fine-tuning pass (not base training).
WARMUP_STEPS     = 30

# Conservative LR for additive pass on merged friction corpus.
# Well below Module 1's original training LR (3e-4) to avoid disrupting
# settled weights. Same as voice calibration pass.
LEARNING_RATE    = 5e-5
MIN_LR           = 5e-6

LOG_INTERVAL     = 50
SAVE_INTERVAL    = 100

# Maximizing the CPU worker count.
# In "Power Saver" mode at half the CPUs, we can process ~40 tokens / second at the 256 block size.
# In "Performance" mode at the same block size we can process ~60 tokens / second.
# I'm hoping to get to 120 tokens per second with using all of the CPUs.
# ...
# In reality, the gains are almost inconsequential,
# even with maximizing the priority of the Python processes.
NUM_WORKERS    = os.cpu_count()
# NUM_WORKERS    = os.cpu_count() // 2


WEB_DIR = Path(__file__).parent.parent / "web"


# BASE_DIR = Path(__file__).resolve().parent
BASE_DIR = Path(__file__).parent.parent.parent

# Repository root (adjust if config.py is not at root)
PROJECT_ROOT = BASE_DIR

DATA_PATH = PROJECT_ROOT / "data" #Path("./data")
DATASETS_PATH = DATA_PATH / "datasets"
DATASET_FILE = DATASETS_PATH / "datasets.json"

CHECKPOINT_DIR      = DATA_PATH / "checkpoints"
EXPORT_DIR          = DATA_PATH / "exports"
CHECKPOINT_PATH     = Path(CHECKPOINT_DIR) / "latest.pt"

TRAINING_LOG_DIR    = DATA_PATH / "training_log"
TRAINING_LOG_DIR.mkdir(parents=True, exist_ok=True)

LOGGER_NAME = "scout-llm"


MODEL_NAME = "Scout"
USER_NAME = "Trey"

# The tokenizer determines Scout's inner vocabulary.
# Changing it post-training would likely be catastrophic.
TOKENIZER_NAME = "mistralai/Mistral-7B-v0.1"

# Assets downloaded from HuggingFace should get dumped here.
# Not datasets.
HUGGINGFACE_CACHE_PATH = Path("./hf_cache")

# This is how many training sequences are processed per optimization step.
# i.e. the tokens / step throughput
BATCH_SIZE = 8


#
# Inference parameters
#

# The expected length of the context window before the model begins hallucinating.
BLOCK_SIZE = 1024


# ──────────────────────────────────────────────────────────────────────────────
# Model Configurations
# ──────────────────────────────────────────────────────────────────────────────

MODEL_TINYSTORIES = {
    # This is the size of the embedding vector for each token.
    # Larger dimensions allow richer representations but increase compute.
    # | Model size | Dim |
    # |---|---|
    # | Small | 256–512 |
    # | Medium | 768–1024 |
    # | Large | 2048+ |
    "dim": 512,

    # This is the number of transformer blocks stacked together.
    # 
    # Each layer performs:
    # * attention
    # * feedforward transformation
    # * residual mixing
    # 
    # More layers → deeper reasoning.
    "layer": 12,

    # This is the number of attention heads per layer.
    # 
    # Each head attends to different relationships.
    # 
    # Example:
    # * head 1 → grammar
    # * head 2 → topic continuity
    # * head 3 → punctuation
    # * etc.
    "heads": 8,

    # Roughly defines the richness of the model's inner world.
    "mlp_ratio": 3.5,

    "dropout": 0.15,

    "block_size": BLOCK_SIZE,
}

# Module 1 — Conversational layer (~20M parameters).
# Stacks on top of frozen Module 0. Trains on SODA + DailyDialog.
# 7 layers × ~2.9M params/layer = ~20.3M. Lighter dropout than Module 0
# because Module 0's frozen representations already provide regularization.
MODEL_CONVERSATIONAL = {
    "dim": 512,
    "layer": 7,
    "heads": 8,
    "mlp_ratio": 3.5,
    "block_size": BLOCK_SIZE,
    "dropout": 0.1,
}

# Module 2 — Reflective layer (planned, not yet sized).
# MODEL_REFLECTIVE = {
#     "dim": 512,
#     "layer": 6,
#     "heads": 8,
#     "mlp_ratio": 4.0,
#     "block_size": BLOCK_SIZE,
#     "dropout": 0.1,
# }

# ──────────────────────────────────────────────────────────────────────────────
# LoRA — Conversational Memory Adapters
# ──────────────────────────────────────────────────────────────────────────────

# Rank of the low-rank decomposition. r=8 gives ~295K params per adapter
# across Module 1's 7 blocks (qkv + out projections). Large enough to hold
# relational texture; small enough that drift per conversation is bounded.
# ──────────────────────────────────────────────────────────────────────────────
# Memory Search
# ──────────────────────────────────────────────────────────────────────────────

# Cosine similarity floor — retrievals below this score are ignored.
MEMORY_SEARCH_MIN_SCORE = 0.4

# Cosine similarity ceiling — retrievals above this are suppressed (too identical,
# or the conversation is already in this territory).
MEMORY_SEARCH_MAX_SCORE = 0.85

# Number of turns on each side of the best-matching turn-pair to include in
# the injected window. 3 → up to 7 turns total (3 before + match + 3 after).
MEMORY_WINDOW_RADIUS = 3

LORA_RANK = 8

# Alpha scales the LoRA contribution: effective_scale = alpha / rank.
# alpha=16 → scale=2.0, keeping the adapter signal comparable to base weights.
LORA_ALPHA = 16

# Merge after every dream cycle so each conversation's influence is immediately
# available to the next. Decay (0.9) bounds the per-conversation contribution
# to 10% of the base — continuous but not volatile.
LORA_MERGE_EVERY = 1

# Where per-conversation LoRA adapters are saved before merging.
LORA_ADAPTERS_DIR = DATA_PATH / "lora_adapters"

# EMA decay for the persistent base LoRA layer.
# base = decay * base + (1 - decay) * weighted_avg(pending)
# 0.9  → each merge contributes 10% new signal; ~22 merges to fade to 10%
# 0.95 → slower fade; ~45 merges to fade to 10%
# 1.0  → no forgetting, pure accumulation
LORA_BASE_DECAY = 0.9

# Path to the persistent base LoRA adapter (Scout's accumulated relational memory).
LORA_BASE_PATH = LORA_ADAPTERS_DIR / "base_lora.pt"

#
# Generation parameters (how the model speaks)
#

# This limits how many tokens the model is allowed to generate in a single response.
# 
# Kept short intentionally — Scout's coherent window at 50M is ~3 sentences.
# Increase as coherence improves with scale.
# MAX_NEW_TOKENS = BLOCK_SIZE // 4
MAX_NEW_TOKENS = 384

# Temperature controls randomness in sampling.
# Lower values → safer, repetitive, predictable.
# Higher values → more creative but more errors.
# Typical range:
# | Temperature | Behavior |
# |---|---|
# | 0.2–0.4 | deterministic |
# | 0.5–0.7 | balanced |
# | 0.8–1.0 | creative |
# | >1.0 | chaotic |
TEMPERATURE    = 0.7   # Try raising this later in the training cycle.

# Top‑K sampling restricts token choices to the K most probable tokens.
# Example:
# 
# If the vocabulary has 32k tokens but TOP_K = 40, the model only samples from the 40 most likely next tokens.
# 
# This reduces:
# * nonsense outputs
# * rare-token glitches
# * degenerate sampling loops
TOP_K          = 40

# This penalizes tokens that already appeared earlier in the response.
# Typical values:
# | Value | Effect |
# |---|---|
# | 1.0 | off |
# | 1.1 | mild |
# | 1.2–1.5 | strong |
REP_PENALTY    = 1.15
