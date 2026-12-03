
from pathlib import Path

import numpy as np
import sys

from inference import model_fn


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Make the project root available for module imports
# ( L'aggiunta di PROJECT_ROOT a sys.path Serve a rendere accessibile il package ml quando eseguiamo direttamente uno script situato in sagemaker/inference/.)
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the original held-out test set
from ml.data_split import X_test, y_test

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

# Verify the original held-out test set
print("\nTest set information:")
print("Test features shape:", X_test.shape)
print("Test target shape:", y_test.shape)
print("Test target distribution:")
print(y_test.value_counts())

assert X_test.shape[1] == 19
assert len(X_test) == len(y_test)

# Generate churn probabilities
local_probabilities = local_model.predict_proba(X_test)[:, 1]
cloud_probabilities = cloud_model.predict_proba(X_test)[:, 1]

# Calculate absolute probability differences
absolute_differences = np.abs(
    local_probabilities - cloud_probabilities
)

mean_difference = np.mean(absolute_differences)
median_difference = np.median(absolute_differences)
max_difference = np.max(absolute_differences)
std_difference = np.std(absolute_differences)
p95_difference = np.percentile(absolute_differences, 95)

print("\nProbability comparison:")
print(f"Mean absolute difference: {mean_difference:.8f}")
print(f"Median absolute difference: {median_difference:.8f}")
print(f"Maximum absolute difference: {max_difference:.8f}")
print(f"Standard deviation: {std_difference:.8f}")
print(f"95th percentile difference: {p95_difference:.8f}")

# Apply classification thresholds
local_predictions = (
    local_probabilities >= local_threshold
).astype(int)

cloud_predictions = (
    cloud_probabilities >= cloud_threshold
).astype(int)

# Compare binary predictions
agreement = np.mean(
    local_predictions == cloud_predictions
)

disagreements = np.sum(
    local_predictions != cloud_predictions
)

print("\nClassification comparison:")
print(f"Total customers: {len(X_test)}")
print(f"Classification agreement: {agreement:.4%}")
print(f"Classification disagreements: {disagreements}")

# Confronto delle performance predittive
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# Evaluate model performance
def evaluate_model(y_true, probabilities, predictions):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions),
        "Recall": recall_score(y_true, predictions),
        "F1-score": f1_score(y_true, predictions),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "Average Precision": average_precision_score(
            y_true, probabilities
        ),
    }


local_metrics = evaluate_model(
    y_test,
    local_probabilities,
    local_predictions,
)

cloud_metrics = evaluate_model(
    y_test,
    cloud_probabilities,
    cloud_predictions,
)


# Build model performance comparison
comparison_df = pd.DataFrame({
    "Local": local_metrics,
    "Cloud": cloud_metrics,
})

comparison_df["Delta (Cloud - Local)"] = (
    comparison_df["Cloud"] - comparison_df["Local"]
)

print("\nModel performance comparison:")
print(comparison_df.round(6).to_string())


# Compare confusion matrices
local_cm = confusion_matrix(
    y_test, local_predictions, labels=[0, 1]
)
cloud_cm = confusion_matrix(
    y_test, cloud_predictions, labels=[0, 1]
)

print("\nLocal confusion matrix:")
print(local_cm)

print("\nCloud confusion matrix:")
print(cloud_cm)

print("\nConfusion matrix difference (Cloud - Local):")
print(cloud_cm - local_cm)
