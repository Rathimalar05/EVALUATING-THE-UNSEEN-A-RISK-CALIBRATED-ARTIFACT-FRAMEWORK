import os
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
LOG_DIR    = os.path.join(BASE_DIR, "logs")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

N_SAMPLES   = 2000
N_FEATURES  = 20
TEST_SIZE   = 0.2
RANDOM_STATE= 42

POISON_FRACTION     = 0.15
LABEL_FLIP_FRACTION = 0.12
FEATURE_NOISE_STD   = 3.0

ISO_CONTAMINATION = 0.10
ZSCORE_THRESH     = 3.5
IQR_MULT          = 2.5

HASH_ALGORITHM    = "sha256"
HASH_REGISTRY     = os.path.join(DATA_DIR, "hash_registry.json")

DRIFT_THRESHOLD   = 0.30
CONF_FLOOR        = 0.55
MONITOR_WINDOW    = 50
