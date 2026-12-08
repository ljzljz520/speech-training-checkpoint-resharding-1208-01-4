"""Pronunciation training sandbox — deterministic dual-lane trainer.

Pure Python standard library only.  The model is an MLP whose parameter
count is fixed at exactly MODEL_PARAMS = 200_000.
"""

from __future__ import annotations

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(PACKAGE_DIR)
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
WAV_DIR = os.path.join(DATA_DIR, "wav")
CHECKPOINT_DIR = os.path.join(WORKSPACE_DIR, "checkpoints")

# --- Audio / feature constants -------------------------------------------------
SAMPLE_RATE = 8000
FRAME_LEN = 256          # 32 ms
FRAME_HOP = 128          # 16 ms
FFT_SIZE = 256           # radix-2, 129 bins up to Nyquist (4 kHz)
N_MEL_BANDS = 40
N_COARSE_BANDS = 24

# --- Vowel inventory (Mandarin basic vowels) -----------------------------------
VOWELS = ("a", "o", "e", "i", "u")
VOWEL_CN = {"a": "啊", "o": "喔", "e": "鹅", "i": "衣", "u": "乌"}
N_CLASSES = len(VOWELS)

# --- Model geometry, chosen so F*H + H + H*K + K == 200_000 exactly ------------
# 195*995 + 995 + 995*5 + 5 = 194025 + 995 + 4975 + 5 = 200000
FEATURE_DIM = (
    N_MEL_BANDS * 3          # mel mean / std / delta ............ 120
    + N_COARSE_BANDS * 2     # coarse spectrum mean / std .......  48
    + 12                     # formant set .......................  12
    + 15                     # prosody set .......................  15
)
HIDDEN_DIM = 995
MODEL_PARAMS = (
    FEATURE_DIM * HIDDEN_DIM + HIDDEN_DIM
    + HIDDEN_DIM * N_CLASSES + N_CLASSES
)
assert FEATURE_DIM == 195
assert MODEL_PARAMS == 200_000, MODEL_PARAMS

# --- Training protocol ---------------------------------------------------------
SEED = 20261208
CHUNK_PER_LANE = 8          # recordings each lane contributes per global update
SAVE_AT_UPDATE = 7
RESUME_STEPS = 3
TOTAL_UPDATES = SAVE_AT_UPDATE + RESUME_STEPS  # 10
LEARNING_RATE = 0.01
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
GRAD_CLIP_NORM = 5.0

# --- Corpus sizes --------------------------------------------------------------
N_SHORT_SENTENCES = 20
N_LONG_SENTENCES = 20
VARIANTS_PER_SENTENCE = 4   # -> 80 short + 80 long recordings
N_EVAL_RECORDINGS = 20      # held-out listening/prediction set

CANONICAL_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "global_update_007")

# --- Cross-version voice-over sign-off -----------------------------------------
SIGNOFF_DIR = os.path.join(DATA_DIR, "signoff")
SIGNOFF_RECORD = os.path.join(SIGNOFF_DIR, "signoffs.json")
SIGNOFF_SHEET_DIR = os.path.join(SIGNOFF_DIR, "sheets")
SIGNOFF_CLIP_DIR = os.path.join(SIGNOFF_DIR, "clips")
N_VERSIONS = 4               # dub versions that can be swapped across four lanes
SIGNOFF_TARGET = 48          # mixed cross-version sign-offs required for acceptance
SIGNOFF_SWITCH_LIMIT_MS = 180.0   # P95 four-lane version-switch latency
SAMPLE_MATCH_TOL = 1         # clip edges may differ from source by at most one sample
