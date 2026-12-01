"""CODTECH Task 2: Predictive Analysis Using Machine Learning.
Run: py -m pip install -U scikit-learn pandas matplotlib
Then: py CODTECH_Task2_RandomForest_Classification.py
Outputs are saved in task2_output beside this script.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay)

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "task2_output"
OUT.mkdir(exist_ok=True)

# Load dataset: target 0 = malignant; target 1 = benign
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print("Class counts:", y.map({0: "malignant", 1: "benign"}).value_counts().to_dict())

# Save dataset with readable diagnosis labels
export = X.copy()
export["diagnosis"] = y.map({0: "malignant", 1: "benign"})
export.to_csv(OUT / "breast_cancer_dataset.csv", index=False)

# Split first; feature selection is fitted only on training data (avoids leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Select 10 features and train Random Forest in one pipeline
model = Pipeline([
    ("feature_selection", SelectKBest(score_func=f_classif, k=10)),
    ("classifier", RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
    ))
])
print("\nTraining Random Forest Classifier...")
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob_benign = model.predict_proba(X_test)[:, 1]

# Metrics: malignant recall is especially important to inspect
metrics = {
    "Accuracy": accuracy_score(y_test, pred),
    "Precision (malignant)": precision_score(y_test, pred, pos_label=0, zero_division=0),
    "Recall (malignant)": recall_score(y_test, pred, pos_label=0, zero_division=0),
    "F1-score (malignant)": f1_score(y_test, pred, pos_label=0, zero_division=0),
    "ROC-AUC (benign as positive)": roc_auc_score(y_test, prob_benign),
}
pd.DataFrame([{"Metric": k, "Value": v} for k, v in metrics.items()]).to_csv(
    OUT / "evaluation_metrics.csv", index=False
)
print("\nEvaluation metrics:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

report = classification_report(
    y_test, pred, labels=[0, 1],
    target_names=["malignant", "benign"], digits=4, zero_division=0
)
print("\nClassification report:\n", report)
(OUT / "classification_report.txt").write_text(report, encoding="utf-8")

pd.DataFrame({
    "Actual": y_test.map({0: "malignant", 1: "benign"}),
    "Predicted": pd.Series(pred, index=y_test.index).map({0: "malignant", 1: "benign"}),
    "Probability_benign": prob_benign
}, index=y_test.index).rename_axis("Sample_ID").to_csv(OUT / "test_predictions.csv")

# Export selected features and their Random Forest importance scores
selector = model.named_steps["feature_selection"]
selected_names = X.columns[selector.get_support()]
importance = model.named_steps["classifier"].feature_importances_
fi = pd.DataFrame({"Feature": selected_names, "Importance": importance})
fi = fi.sort_values("Importance", ascending=False)
fi.to_csv(OUT / "selected_features_and_importance.csv", index=False)

# Confusion matrix: rows/columns ordered malignant, benign
cm = confusion_matrix(y_test, pred, labels=[0, 1])
ConfusionMatrixDisplay(cm, display_labels=["malignant", "benign"]).plot(
    cmap="Blues", values_format="d"
)
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=300)
plt.close()

RocCurveDisplay.from_predictions(y_test, prob_benign)
plt.title("Random Forest - ROC Curve (Benign Class)")
plt.tight_layout()
plt.savefig(OUT / "roc_curve.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 6))
plt.barh(fi["Feature"][::-1], fi["Importance"][::-1])
plt.xlabel("Feature importance")
plt.title("Random Forest - Selected Feature Importance")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=300)
plt.close()

print(f"\nCompleted. Output folder: {OUT}")
print("This is an educational model, not a clinical diagnostic tool.")
