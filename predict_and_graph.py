import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load model & vectorizer
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Load new dataset
df = pd.read_csv("real_fake_dataset_2000.csv")  # must contain text + label

X_new = tfidf.transform(df["content"])
y_true = df["label"]

y_pred = model.predict(X_new)

# Accuracy
correct = (y_pred == y_true).sum()
incorrect = len(df) - correct
accuracy = correct / len(df) * 100

print("Total Samples:", len(df))
print("Correct Predictions:", correct, f"({accuracy:.2f}%)")
print("Incorrect Predictions:", incorrect, f"({100-accuracy:.2f}%)")

# Bar graph of correct vs incorrect
plt.figure(figsize=(6,4))
plt.bar(["Correct", "Incorrect"], [correct, incorrect])
plt.xlabel("Prediction Type")
plt.ylabel("Count")
plt.title("Model Prediction Results")
plt.show()
