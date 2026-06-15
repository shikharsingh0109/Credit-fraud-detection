import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    confusion_matrix, 
    ConfusionMatrixDisplay,
    accuracy_score
)
from sklearn.preprocessing import LabelEncoder

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("german_credit_data.csv")

print("Dataset Shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())

# =========================
# DATA PREPROCESSING
# =========================

# Remove unnecessary column
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Fill missing values
df["Saving accounts"] = df["Saving accounts"].fillna("unknown")
df["Checking account"] = df["Checking account"].fillna("unknown")

# =========================
# CREATE/MAP TARGET VARIABLE
# =========================

# Option 1: If dataset has actual "Risk" column with text values
if "Risk" in df.columns and df["Risk"].dtype == 'object':
    # Map good=0 (low risk), bad=1 (high risk)
    df["Risk"] = df["Risk"].map({"good": 0, "bad": 1})
    print("\n✓ Using actual Risk column from dataset")

# Option 2: If no Risk column, create based on credit amount
# (This is NOT ideal but used for demonstration)
else:
    print("\n⚠ Warning: Creating synthetic target variable")
    df["Risk"] = (df["Credit amount"] > df["Credit amount"].median()).astype(int)

# Check target distribution
print("\nTarget Variable Distribution:")
print(df["Risk"].value_counts())
print(f"\nClass Balance: {df['Risk'].value_counts(normalize=True)}")

# =========================
# ENCODE CATEGORICAL DATA
# =========================

# Identify categorical columns
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

print(f"\nCategorical Columns: {categorical_cols}")

# Store original column names for later use
original_cols = df.columns.tolist()

# One-Hot Encoding (Better than Label Encoding for nominal data)
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print(f"\nShape after encoding: {df_encoded.shape}")

# =========================
# FEATURES & TARGET
# =========================

# Separate features and target
X = df_encoded.drop(columns=["Risk"])
y = df_encoded["Risk"]

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nFeature names:\n{X.columns.tolist()}")

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y  # Maintain class distribution
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# =========================
# MODEL TRAINING
# =========================

print("\n" + "="*50)
print("TRAINING RANDOM FOREST MODEL")
print("="*50)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("✓ Model trained successfully")

# =========================
# CROSS-VALIDATION
# =========================

print("\n" + "="*50)
print("CROSS-VALIDATION")
print("="*50)

cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')

print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# =========================
# PREDICTIONS
# =========================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =========================
# EVALUATION METRICS
# =========================

print("\n" + "="*50)
print("MODEL EVALUATION")
print("="*50)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

# ROC-AUC Score
roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Score: {roc_auc:.4f}")

# Classification Report
print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))

# =========================
# CONFUSION MATRIX
# =========================

print("\n" + "="*50)
print("CONFUSION MATRIX")
print("="*50)

cm = confusion_matrix(y_test, y_pred)
print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Low Risk', 'High Risk']
)
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix - German Credit Risk')
plt.savefig("confusion_matrix.png", bbox_inches="tight", dpi=300)
print("\n✓ Confusion matrix saved as 'confusion_matrix.png'")
plt.close()

# =========================
# FEATURE IMPORTANCE
# =========================

print("\n" + "="*50)
print("FEATURE IMPORTANCE")
print("="*50)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print(importance_df.head(15))

# Plot Feature Importance
plt.figure(figsize=(10, 8))
top_features = importance_df.head(15)
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 15 Feature Importance - Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", bbox_inches="tight", dpi=300)
print("\n✓ Feature importance plot saved as 'feature_importance.png'")
plt.close()

# =========================
# SHAP EXPLAINABILITY
# =========================

print("\n" + "="*50)
print("SHAP ANALYSIS")
print("="*50)

print("\nGenerating SHAP values (this may take a moment)...")

# Use TreeExplainer for faster computation with tree models
explainer = shap.TreeExplainer(model)

# Calculate SHAP values for test set
shap_values = explainer.shap_values(X_test)

# If binary classification, shap_values might be a list
if isinstance(shap_values, list):
    shap_values = shap_values[1]  # Use values for class 1 (High Risk)

print("✓ SHAP values calculated")

# SHAP Summary Plot (Feature Importance)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("SHAP Feature Importance")
plt.tight_layout()
plt.savefig("shap_feature_importance.png", bbox_inches="tight", dpi=300)
print("✓ SHAP feature importance saved as 'shap_feature_importance.png'")
plt.close()

# SHAP Summary Plot (Detailed)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP Summary Plot - Feature Impact on Risk Prediction")
plt.tight_layout()
plt.savefig("shap_summary_plot.png", bbox_inches="tight", dpi=300)
print("✓ SHAP summary plot saved as 'shap_summary_plot.png'")
plt.close()

# =========================
# SHAP WATERFALL PLOT (Single Prediction)
# =========================

# Explain a single high-risk prediction
high_risk_idx = np.where(y_pred == 1)[0]

if len(high_risk_idx) > 0:
    sample_idx = high_risk_idx[0]
    
    plt.figure(figsize=(10, 8))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[sample_idx],
            base_values=explainer.expected_value if isinstance(explainer.expected_value, float) else explainer.expected_value[1],
            data=X_test.iloc[sample_idx],
            feature_names=X_test.columns.tolist()
        ),
        show=False
    )
    plt.title(f"SHAP Waterfall Plot - Sample Prediction (Index: {sample_idx})")
    plt.tight_layout()
    plt.savefig("shap_waterfall_plot.png", bbox_inches="tight", dpi=300)
    print("✓ SHAP waterfall plot saved as 'shap_waterfall_plot.png'")
    plt.close()

# =========================
# SAMPLE PREDICTIONS
# =========================

print("\n" + "="*50)
print("SAMPLE PREDICTIONS")
print("="*50)

sample_results = pd.DataFrame({
    "Actual": y_test.values[:15],
    "Predicted": y_pred[:15],
    "Probability": y_prob[:15].round(4)
})

sample_results["Correct"] = sample_results["Actual"] == sample_results["Predicted"]

print(sample_results)

# =========================
# MODEL INSIGHTS
# =========================

print("\n" + "="*50)
print("MODEL INSIGHTS")
print("="*50)

# Prediction distribution
pred_dist = pd.Series(y_pred).value_counts()