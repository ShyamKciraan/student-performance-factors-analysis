# =====================================================
# STUDENT PERFORMANCE FACTORS – BEGINNER FRIENDLY
# =====================================================

# ── 1. Import Libraries ───────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier

# ── 2. Load Dataset ───────────────────────────────
df = pd.read_csv("StudentPerformanceFactors.csv")

# ── 3. Fill Missing Values ────────────────────────
for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include=["object", "str"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ── 4. Encode Categorical Columns ────────────────
ordinal_map = {
    'Motivation_Level':           {'Low': 0, 'Medium': 1, 'High': 2},
    'Family_Income':              {'Low': 0, 'Medium': 1, 'High': 2},
    'Parental_Involvement':       {'Low': 0, 'Medium': 1, 'High': 2},
    'Teacher_Quality':            {'Low': 0, 'Medium': 1, 'High': 2},
    'Access_to_Resources':        {'Low': 0, 'Medium': 1, 'High': 2},
    'Distance_from_Home':         {'Near': 0, 'Moderate': 1, 'Far': 2},
    'Peer_Influence':             {'Negative': 0, 'Neutral': 1, 'Positive': 2},
    'Parental_Education_Level':   {'High School': 0, 'College': 1, 'Postgraduate': 2},
    'Extracurricular_Activities': {'No': 0, 'Yes': 1},
    'Internet_Access':            {'No': 0, 'Yes': 1},
    'Learning_Disabilities':      {'No': 0, 'Yes': 1},
    'School_Type':                {'Public': 0, 'Private': 1},
    'Gender':                     {'Male': 0, 'Female': 1}
}

for col, mapping in ordinal_map.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

# ── 5. Split Features & Target ────────────────────
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# ── 6. Scale Features ────────────────────────────
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# ── 7. Train-Test Split ───────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =====================================================
# OUTPUT 1 — Regression Model Comparison
# =====================================================
reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
}

reg_results = {}

print("=" * 50)
print("  REGRESSION MODEL COMPARISON (Test Set)")
print("=" * 50)
print(f"{'Model':<25} {'MAE':>6}  {'RMSE':>6}  {'R²':>7}")
print("-" * 50)

for name, model in reg_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    reg_results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"{name:<25} {mae:>6.2f}  {rmse:>6.2f}  {r2:>7.4f}")

# Bar chart – MAE, RMSE, R² side by side
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
metrics = ["MAE", "RMSE", "R2"]
colors  = ["#4C9BE8", "#E8844C", "#4CE89B"]

for ax, metric, color in zip(axes, metrics, colors):
    names  = list(reg_results.keys())
    values = [reg_results[n][metric] for n in names]
    bars = ax.bar(names, values, color=color, edgecolor="black", width=0.5)
    ax.set_title(f"Regression – {metric}", fontsize=12, fontweight="bold")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

plt.suptitle("OUTPUT 1 — Regression Model Comparison on Test Set",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("output1_regression_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] output1_regression_comparison.png\n")

# =====================================================
# OUTPUT 2 — Classification Model Comparison
# =====================================================

# Bin exam scores into 3 classes: Low / Medium / High
y_class = pd.cut(y, bins=[0, 59, 79, 101], labels=["Low", "Medium", "High"])

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42, stratify=y_class
)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Decision Tree":       DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random Forest Clf":   RandomForestClassifier(n_estimators=100, random_state=42)
}

clf_results  = {}
trained_clfs = {}

print("=" * 50)
print("  CLASSIFICATION MODEL COMPARISON (Test Set)")
print("=" * 50)

for name, clf in clf_models.items():
    clf.fit(Xc_train, yc_train)
    yc_pred = clf.predict(Xc_test)
    report   = classification_report(yc_test, yc_pred, output_dict=True)
    acc      = report["accuracy"]
    macro_f1 = report["macro avg"]["f1-score"]
    clf_results[name]  = {"Accuracy": acc, "Macro F1": macro_f1}
    trained_clfs[name] = (clf, yc_pred)
    print(f"\n{name}")
    print(classification_report(yc_test, yc_pred))

# Bar chart – Accuracy & Macro F1
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, metric, color in zip(axes, ["Accuracy", "Macro F1"], ["#7B68EE", "#FF7F50"]):
    names  = list(clf_results.keys())
    values = [clf_results[n][metric] for n in names]
    bars = ax.bar(names, values, color=color, edgecolor="black", width=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Classification – {metric}", fontsize=12, fontweight="bold")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

plt.suptitle("OUTPUT 2 — Classification Model Comparison on Test Set",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("output2_classification_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] output2_classification_comparison.png\n")

# =====================================================
# OUTPUT 3 — Confusion Matrix (Best Classifier)
# =====================================================
best_clf_name  = max(clf_results, key=lambda n: clf_results[n]["Accuracy"])
best_clf, best_pred = trained_clfs[best_clf_name]

cm = confusion_matrix(yc_test, best_pred, labels=["Low", "Medium", "High"])

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Low", "Medium", "High"])
disp.plot(ax=ax, colorbar=True, cmap="Blues")
ax.set_title(f"OUTPUT 3 — Confusion Matrix\n({best_clf_name})",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("output3_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"[Saved] output3_confusion_matrix.png  (best model: {best_clf_name})\n")

# =====================================================
# OUTPUT 4 — Top 10 Feature Importances
# =====================================================

# The Random Forest Regressor was already trained in Output 1
rf_model    = reg_models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top10       = importances.sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(top10.index[::-1], top10.values[::-1],
               color="#4C9BE8", edgecolor="black")
ax.set_xlabel("Importance Score", fontsize=11)
ax.set_title("OUTPUT 4 — Top 10 Feature Importances\n(Random Forest Regressor)",
             fontsize=13, fontweight="bold")

for bar, val in zip(bars, top10.values[::-1]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("output4_feature_importances.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] output4_feature_importances.png\n")

# =====================================================
# OUTPUT 5 — Bias-Variance Analysis
# =====================================================

print("=" * 60)
print("  BIAS-VARIANCE ANALYSIS (Overfitting / Underfitting)")
print("=" * 60)
print(f"{'Model':<25} {'Train R²':>10}  {'Test R²':>9}  {'Gap':>8}  {'Verdict':>15}")
print("-" * 60)

bv_results = {}

for name, model in reg_models.items():
    train_r2 = r2_score(y_train, model.predict(X_train))
    test_r2  = r2_score(y_test,  model.predict(X_test))
    gap      = train_r2 - test_r2

    if gap > 0.10:
        verdict = "Overfitting ⚠️"
    elif test_r2 < 0.50:
        verdict = "Underfitting ⚠️"
    else:
        verdict = "Good Fit ✅"

    bv_results[name] = {"Train R2": train_r2, "Test R2": test_r2, "Gap": gap}
    print(f"{name:<25} {train_r2:>10.4f}  {test_r2:>9.4f}  {gap:>8.4f}  {verdict:>15}")

# Grouped bar chart – Train vs Test R²
names     = list(bv_results.keys())
train_r2s = [bv_results[n]["Train R2"] for n in names]
test_r2s  = [bv_results[n]["Test R2"]  for n in names]

x = np.arange(len(names))
w = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - w/2, train_r2s, width=w, label="Train R²",
            color="#4C9BE8", edgecolor="black")
b2 = ax.bar(x + w/2, test_r2s,  width=w, label="Test R²",
            color="#E8844C", edgecolor="black")

ax.set_xticks(x)
ax.set_xticklabels(names, rotation=10, fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel("R² Score")
ax.set_title("OUTPUT 5 — Bias-Variance Analysis\n(Train R² vs Test R²)",
             fontsize=13, fontweight="bold")
ax.legend()
ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="Perfect Score")

for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("output5_bias_variance.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] output5_bias_variance.png")
print("\n✅ All 5 outputs generated successfully!")