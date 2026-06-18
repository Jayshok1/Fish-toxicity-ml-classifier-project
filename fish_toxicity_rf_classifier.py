# =============================================================================
# RANDOM FOREST CLASSIFIER
# Behavioural and Glycemic Biomarkers of Chromium Toxicity in Clarias gariepinus
# =============================================================================
# Dataset:  Fish_Toxicity_Dataset.xlsx (720 observations)
# Features: Concentration_mgL, Exposure_Time_h, Opercular_Rate,
#           Caudal_Rate, Blood_Glucose_mmolL, Mortality
# Target:   Stress_Category (Low / Moderate / High / Critical)
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------------------------------------------
# 1. LOAD DATA
# -----------------------------------------------------------------------------
df = pd.read_excel("Fish_Toxicity_Dataset.xlsx", sheet_name="ML-Ready Dataset")

# Drop rows where physiological values are missing (dead fish)
df = df.dropna()

print(f"Dataset loaded: {df.shape[0]} observations, {df.shape[1]} columns")
print(df.head())

# -----------------------------------------------------------------------------
# 2. ASSIGN STRESS CATEGORY LABELS
# -----------------------------------------------------------------------------
def assign_stress(conc):
    if conc <= 100:
        return "Low"
    elif conc == 150:
        return "Moderate"
    elif conc == 200:
        return "High"
    else:
        return "Critical"

df["Stress_Category"] = df["Concentration_mgL"].apply(assign_stress)

print("\nClass distribution:")
print(df["Stress_Category"].value_counts())

# -----------------------------------------------------------------------------
# 3. DEFINE FEATURES (X) AND TARGET (y)
# -----------------------------------------------------------------------------
feature_cols = [
    "Concentration_mgL",
    "Exposure_Time_h",
    "Opercular_Rate",
    "Caudal_Rate",
    "Blood_Glucose_mmolL",
    "Mortality"
]

X = df[feature_cols]
y = df["Stress_Category"]

# -----------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT  (80% / 20%, stratified)
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} observations")
print(f"Testing set:  {X_test.shape[0]} observations")

# -----------------------------------------------------------------------------
# 5. TRAIN RANDOM FOREST CLASSIFIER
# -----------------------------------------------------------------------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)
print("\nModel training complete.")

# -----------------------------------------------------------------------------
# 6. PREDICTIONS & PERFORMANCE METRICS
# -----------------------------------------------------------------------------
y_pred = rf_model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall    = recall_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print("========================================")

print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=["Low", "Moderate", "High", "Critical"]))

# -----------------------------------------------------------------------------
# 7. CONFUSION MATRIX
# -----------------------------------------------------------------------------
class_order = ["Low", "Moderate", "High", "Critical"]
cm = confusion_matrix(y_test, y_pred, labels=class_order)

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_order, yticklabels=class_order)
plt.title("Confusion Matrix — Random Forest Classifier", fontsize=13)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved as confusion_matrix.png")

# -----------------------------------------------------------------------------
# 8. FEATURE IMPORTANCE
# -----------------------------------------------------------------------------
importances = rf_model.feature_importances_
feat_df = pd.DataFrame({
    "Feature":    feature_cols,
    "Importance": importances
}).sort_values("Importance", ascending=False)

print("\nFeature Importance Scores:")
print(feat_df.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.barh(feat_df["Feature"][::-1], feat_df["Importance"][::-1], color="steelblue")
plt.xlabel("Importance Score")
plt.title("Random Forest — Feature Importance", fontsize=13)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Feature importance plot saved as feature_importance.png")

# -----------------------------------------------------------------------------
# 9. SAVE PREDICTIONS TO CSV (optional)
# -----------------------------------------------------------------------------
results_df = X_test.copy()
results_df["Actual_Category"]    = y_test.values
results_df["Predicted_Category"] = y_pred
results_df.to_csv("rf_predictions.csv", index=False)
print("\nPredictions saved to rf_predictions.csv")
