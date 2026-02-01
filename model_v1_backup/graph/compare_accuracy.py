import pandas as pd
from sklearn.metrics import accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt

# Load datasets
old_df = pd.read_csv("old_dataset.csv", encoding="latin1")
new_df = pd.read_csv("new_dataset.csv", encoding="latin1")

# Map old labels: real -> 0, fake -> 1
old_df["Label"] = old_df["Label"].str.lower().map({"real": 0, "fake": 1})

# Drop missing values if any
old_df = old_df.dropna(subset=["Label"])
new_df = new_df.dropna(subset=["accuracy_avg"])

# Align lengths if datasets differ
min_len = min(len(old_df), len(new_df))
old_labels = old_df["Label"][:min_len].astype(int)
new_probs = new_df["accuracy_avg"][:min_len]

# Round probabilities to get predicted 0/1
new_predictions = new_probs.round().astype(int)

# ✅ Accuracy calculation
accuracy = accuracy_score(old_labels, new_predictions)
print(f"\n✅ The accuracy of the new model is {accuracy * 100:.2f}%\n")

# ✅ ROC curve
fpr, tpr, _ = roc_curve(old_labels, new_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color="blue", label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - New Model")
plt.legend(loc="lower right")
plt.grid(True)

# Save ROC curve as PNG
plt.savefig("roc_curve_new_model.png", dpi=300, bbox_inches="tight")
plt.close()
