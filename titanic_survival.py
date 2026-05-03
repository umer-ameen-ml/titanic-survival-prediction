import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv(r"D:\titanic\train.csv")

# =========================
# 2. DATA PREPROCESSING
# =========================
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Cabin"] = df["Cabin"].fillna("Unknown")
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

X = df.drop("Survived", axis=1)
y = df["Survived"]

# =========================
# 3. FEATURE ENCODING
# =========================
X = pd.get_dummies(X, drop_first=True)
X = X.astype(float)

# =========================
# 4. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=43
)

# =========================
# 5. SMOTE
# =========================
smote = SMOTE()
X_train_smo, y_train_smo = smote.fit_resample(X_train, y_train)
print("After SMOTE:", pd.Series(y_train_smo).value_counts())

# =========================
# 6. BASELINE MODEL
# =========================
dtcc = DecisionTreeClassifier(max_depth=3, criterion="gini")
dtcc.fit(X_train_smo, y_train_smo)
y_cad = dtcc.predict(X_test)

mapping = {0: "Dead", 1: "Survived"}
uet_prid = [mapping[i] for i in y_cad]
print("Predictions (first 10):\n", uet_prid[:10])
print("Accuracy (Baseline):", accuracy_score(y_test, y_cad))

# =========================
# 7. GRIDSEARCHCV
# =========================
param_dist = {
    "criterion": ["entropy", "gini"],
    "max_depth": [1, 2, 3, 4, 5, 6, None]
}

goga = GridSearchCV(
    estimator=DecisionTreeClassifier(),
    param_grid=param_dist,
    cv=10
)
goga.fit(X_train_smo, y_train_smo)

print("Best Params:", goga.best_params_)
print("Best Score:", goga.best_score_)

# =========================
# 8. BEST MODEL PREDICTION
# =========================
best_model = goga.best_estimator_
y_pred_best = best_model.predict(X_test)
print("Accuracy (Best Model):", accuracy_score(y_test, y_pred_best))

# =========================
# STYLE SETTINGS
# =========================
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d2e",
    "axes.edgecolor": "#2e3250",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "text.color": "#c9d1d9",
    "grid.color": "#2e3250",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "font.family": "monospace",
})

# =========================
# GRAPH 1: BEFORE vs AFTER SMOTE
# =========================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor("#0f1117")
fig.suptitle("Class Distribution — Before vs After SMOTE", fontsize=15, fontweight="bold", color="#58a6ff", y=1.02)

colors = ["#ff4d6d", "#00d4aa"]

before_counts = y_train.value_counts().sort_index()
bars1 = axes[0].bar(["Dead", "Survived"], before_counts.values, color=colors, width=0.5, edgecolor="#0f1117", linewidth=1.5)
axes[0].set_title("Before SMOTE", fontsize=12, color="#8b949e", pad=10)
axes[0].set_ylabel("Count", fontsize=10)
axes[0].yaxis.grid(True)
axes[0].set_axisbelow(True)
for bar in bars1:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=11, color="white", fontweight="bold")

after_counts = pd.Series(y_train_smo).value_counts().sort_index()
bars2 = axes[1].bar(["Dead", "Survived"], after_counts.values, color=colors, width=0.5, edgecolor="#0f1117", linewidth=1.5)
axes[1].set_title("After SMOTE", fontsize=12, color="#8b949e", pad=10)
axes[1].set_ylabel("Count", fontsize=10)
axes[1].yaxis.grid(True)
axes[1].set_axisbelow(True)
for bar in bars2:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=11, color="white", fontweight="bold")

plt.tight_layout()
plt.savefig("smote_distribution.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()

# =========================
# GRAPH 2: CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1a1d2e")

im = ax.imshow(cm, cmap="Blues", alpha=0.85)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Dead", "Survived"], fontsize=12)
ax.set_yticklabels(["Dead", "Survived"], fontsize=12)
ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
ax.set_ylabel("Actual Label", fontsize=12, labelpad=10)
ax.set_title("Confusion Matrix — Best Model", fontsize=14, fontweight="bold", color="#58a6ff", pad=15)

for i in range(2):
    for j in range(2):
        color = "white" if cm[i][j] > cm.max() / 2 else "#c9d1d9"
        ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                fontsize=22, fontweight="bold", color=color)

cbar = plt.colorbar(im, ax=ax)
cbar.ax.yaxis.set_tick_params(color="#8b949e")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()

# =========================
# GRAPH 3: FEATURE IMPORTANCE
# =========================
importances = best_model.feature_importances_
features = list(X_train.columns)
indices = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)[:10]
top_features = [features[i] for i in indices]
top_importances = [importances[i] for i in indices]

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1a1d2e")

bar_colors = ["#58a6ff" if i == 0 else "#1f6feb" for i in range(len(top_features))]
bars = ax.barh(top_features[::-1], top_importances[::-1], color=bar_colors[::-1],
               edgecolor="#0f1117", linewidth=1, height=0.6)

ax.set_xlabel("Importance Score", fontsize=11, labelpad=10)
ax.set_title("Top 10 Feature Importances — Best Model", fontsize=14, fontweight="bold", color="#58a6ff", pad=15)
ax.xaxis.grid(True)
ax.set_axisbelow(True)

for bar, val in zip(bars, top_importances[::-1]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9, color="#8b949e")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.show()

# =========================
# 9. RESULTS
# =========================
print("\nFeature Importances:")
for importance, name in sorted(
    zip(best_model.feature_importances_, X_train.columns),
    reverse=True
):
    print(f"  {name}: {importance:.4f}")
