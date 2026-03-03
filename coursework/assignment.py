
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from imblearn.over_sampling import SMOTE

sns.set_style("whitegrid")

# ---------------------------
# 2. Generate Synthetic Dataset
# ---------------------------
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.9, 0.1],      # Imbalanced dataset
    random_state=42
)

feature_names = [
    "Temperature", "Vibration", "Pressure", "Humidity",
    "Voltage", "Current", "Rotation_Speed",
    "Torque", "Wear_Level", "Operating_Hours"
]

data = pd.DataFrame(X, columns=feature_names)
data["Failure"] = y

print("Dataset Shape:", data.shape)
print("\nClass Distribution:\n", data["Failure"].value_counts())

# ---------------------------
# 3. Figure 1 – Before SMOTE
# ---------------------------
plt.figure()
sns.countplot(x="Failure", data=data)
plt.title("Figure 1: Class Distribution Before SMOTE")
plt.show()

# ---------------------------
# 4. Train-Test Split
# ---------------------------
X = data.drop("Failure", axis=1)
y = data["Failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ---------------------------
# 5. Apply SMOTE (Balance Training Set)
# ---------------------------
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

balanced_df = pd.DataFrame(X_train_balanced, columns=feature_names)
balanced_df["Failure"] = y_train_balanced

# ---------------------------
# 6. Figure 2 – After SMOTE
# ---------------------------
plt.figure()
sns.countplot(x="Failure", data=balanced_df)
plt.title("Figure 2: Class Distribution After SMOTE")
plt.show()

# ---------------------------
# 7. Feature Scaling (LR only)
# ---------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# 8. Train Models
# ---------------------------
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train_balanced)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rf_model.fit(X_train_balanced, y_train_balanced)

# ---------------------------
# 9. Predictions
# ---------------------------
lr_pred = lr_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test)

# ---------------------------
# 10. Evaluation Metrics
# ---------------------------
def evaluate_model(name, y_true, y_pred):
    print(f"\n===== {name} =====")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1 Score :", f1_score(y_true, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred))

evaluate_model("Logistic Regression", y_test, lr_pred)
evaluate_model("Random Forest", y_test, rf_pred)

# ---------------------------
# 11. Figure 3 – LR Confusion Matrix
# ---------------------------
plt.figure()
sns.heatmap(confusion_matrix(y_test, lr_pred),
            annot=True, fmt="d", cmap="Blues")
plt.title("Figure 3: Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------------------
# 12. Figure 4 – RF Confusion Matrix
# ---------------------------
plt.figure()
sns.heatmap(confusion_matrix(y_test, rf_pred),
            annot=True, fmt="d", cmap="Greens")
plt.title("Figure 4: Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------------------
# 13. Figure 5 – ROC Curve (Both Models)
# ---------------------------
lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
rf_prob = rf_model.predict_proba(X_test)[:, 1]

lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

lr_auc = auc(lr_fpr, lr_tpr)
rf_auc = auc(rf_fpr, rf_tpr)

plt.figure()
plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {lr_auc:.3f})")
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("Figure 5: ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# ---------------------------
# 14. Figure 6 – Random Forest Feature Importance
# ---------------------------
importances = rf_model.feature_importances_
sorted_idx = np.argsort(importances)

plt.figure()
plt.barh(np.array(feature_names)[sorted_idx],
         importances[sorted_idx])
plt.title("Figure 6: Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.show()

# ---------------------------
# 15. Figure 7 – Logistic Regression Coefficients
# ---------------------------
coefficients = lr_model.coef_[0]
sorted_idx = np.argsort(coefficients)

plt.figure()
plt.barh(np.array(feature_names)[sorted_idx],
         coefficients[sorted_idx])
plt.title("Figure 7: Logistic Regression Feature Coefficients")
plt.xlabel("Coefficient Value")
plt.show()

print("\n✔ Project Execution Completed Successfully!")
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Predict on TEST set (important)
y_test_pred = lr_model.predict(X_test_scaled)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_test_pred)

# Plot
plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Healthy", "Failure"],
            yticklabels=["Healthy", "Failure"])

plt.title("Confusion Matrix - Logistic Regression (SMOTE, Test Set)")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.show()