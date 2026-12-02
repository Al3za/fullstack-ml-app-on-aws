
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from inference import model_fn


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOCAL_MODEL_DIR = PROJECT_ROOT / "ml" / "models" / "artifacts"
CLOUD_MODEL_DIR = PROJECT_ROOT / "ml" / "models" / "cloud_artifacts"


# Load both model artifacts
local_artifacts = model_fn(str(LOCAL_MODEL_DIR))
cloud_artifacts = model_fn(str(CLOUD_MODEL_DIR))

local_model = local_artifacts["model"]
cloud_model = cloud_artifacts["model"]

local_threshold = local_artifacts["threshold"]
cloud_threshold = cloud_artifacts["threshold"]


print("Local model:", type(local_model).__name__)
print("Cloud model:", type(cloud_model).__name__)

print("Local threshold:", local_threshold)
print("Cloud threshold:", cloud_threshold)

assert local_threshold == cloud_threshold == 0.35

print("Both models loaded successfully.")
