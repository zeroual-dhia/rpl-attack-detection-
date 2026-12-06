"""Central configuration: paths, column names, feature groups."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

TARGET = "target"          # 0 = benign, 1 = malicious
GROUP_COL = "second_frame"  # packets captured in the same second form one group
ID_COL = "packet_id"
RANDOM_STATE = 42
N_SPLITS = 5

CATEGORICAL_FEATURES = [
    "protocol", "info", "src_type", "dest_type", "length_category", "protocol_info",
]

# Feature sets used in the ablation study (notebook 02)
BASE_FEATURES = ["packet_duration", "protocol", "info", "src_type", "dest_type"]
PACKET_FEATURES = ["duration_log", "length_category", "protocol_info"]
GROUP_FEATURES = [
    "burst_size", "group_mean_duration", "group_std_duration",
    "group_max_duration", "group_mean_length", "group_std_length",
]
