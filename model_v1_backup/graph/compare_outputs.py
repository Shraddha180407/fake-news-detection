import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
old_df = pd.read_csv("old_dataset.csv", encoding="latin1")
new_df = pd.read_csv("new_dataset.csv", encoding="latin1")

# --- Prepare Old Dataset (0 = Fake, 1 = Real) ---
if "label" in old_df.columns:
    old_df["label"] = old_df["label"].map({"real": 1, "fake": 0})
elif "Label" in old_df.columns:
    old_df["label"] = old_df["Label"].map({"real": 1, "fake": 0})
else:
    raise KeyError("No column named 'label' or 'Label' found in old dataset")

# Trim to first 300 rows
old_trimmed = old_df.head(300)
new_trimmed = new_df.head(300)

# --- Plot: Raw Output Comparison (0/1 vs Probabilities) ---
plt.figure(figsize=(12, 6))
plt.plot(old_trimmed.index, old_trimmed["label"], label="Old Dataset (Binary 0/1)", 
         marker="o", linestyle="-", alpha=0.7, color="red")
plt.plot(new_trimmed.index, new_trimmed["accuracy_avg"], label="New Dataset (Probability)", 
         marker="x", linestyle="-", alpha=0.7, color="blue")

plt.title("Comparison of Old vs New Dataset Outputs (First 300 Entries)")
plt.xlabel("Data Point Index")
plt.ylabel("Output Value")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

# Save and Show
plt.savefig("dataset_output_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
