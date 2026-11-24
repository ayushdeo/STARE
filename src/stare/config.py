"""
Fixed configuration: slide set, acquisition unit, budgets, imputer, policy and statistics settings, seeds.

Every script reads these values; none was tuned on the registered results.
"""
from __future__ import annotations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("data")
RESULTS_ROOT = Path("results")
CACHE_ROOT = Path("cache")

PLATFORM = "visium_hd"
PLATFORM_FALLBACK = "visium"

SCALE_TISSUES = ["prostate", "kidney", "lung", "colon"]

HEST_DATASET_REPO = "MahmoodLab/hest"
HEST_METADATA_FILE = "HEST_v1_3_0.csv"
HEST_SAMPLE_IDS: dict[str, list[str]] = {
    "prostate": ["TENX174", "TENX40", "MEND160", "TENX46", "TENX41", "MEND144"],
    "kidney": ["TENX173", "TENX71", "INT21", "INT19"],
    "lung": ["TENX171", "TENX170", "TENX163", "TENX72", "TENX62", "MISC20"],
    "colon": ["TENX156", "TENX155", "TENX70", "TENX92", "MISC47", "ZEN48"],
}

REGION_UM = 112.0
PATCH_PX = 224
TARGET_MAG = 20
MICRONS_PER_PATCH = 112.0

REGION_MODE = "spot"

BUDGET_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20]
ACQUISITION_ROUND_SIZE = 1

SWEEP_BUDGET_FRACTIONS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
RANDOM_SEEDS = [0, 1, 2, 3, 4]
SWEEP_IMPUTERS = ["knn", "kriging", "graphflow"]

CI_TISSUES = ["prostate", "kidney", "lung", "colon"]
CI_BOOTSTRAP = 5000
CI_ALPHA = 0.05
CI_SEED = 2021

N_HVG = 50
MIN_SPOT_FRACTION = 0.10
EXPRESSION_TRANSFORM = "log1p"
EVAL_FULL_TRANSCRIPTOME = True

IMAGE_ENCODER = "uni2h"
IMAGE_EMB_DIM = 1536

IMPUTER = "knn"
IMPUTER_KNN_K = 10
IMPUTER_KNN_METRIC = "cosine"
IMPUTER_SPACE = "joint"
IMPUTER_JOINT_ALPHA = 0.5

GREEDY_CRITERION = "error_reduction"
GREEDY_ER_K = 15

KRIGING_PCA_DIM = 64
KRIGING_RIDGE_ALPHA = 10.0
KRIGING_RESID_K = 10

FLOW_PCA_DIM = 64
FLOW_RFF_DIM = 512
FLOW_RIDGE_ALPHA = 10.0
FLOW_GRAPH_K = 8
FLOW_STEPS = 20
FLOW_STEP_SIZE = 0.5

PLACEMENT_PCA_DIM = 64
PLACEMENT_LENGTHSCALE = 1.0
PLACEMENT_NOISE = 1e-2

METRICS = ["pcc_mean", "pcc_top50", "mse", "morans_i"]
PRIMARY_METRIC = "pcc_top50"

SPLIT = "patient_stratified"
SEED = 2021

DEVICE = "cuda"
BATCH_SIZE_EMB = 128
NUM_WORKERS = 4
