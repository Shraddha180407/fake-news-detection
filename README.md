# 📰 Fake News Detection using Hybrid LSTM

![Python](https://img.shields.io/badge/Python-3.9-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-orange)

A **machine learning project** that uses a **Hybrid LSTM model** combining deep learning on text with structured sentiment features to detect fake news with high accuracy.

---

## 🔍 About

This project implements a **hybrid deep learning model** for **fake news detection**.  
It integrates:
- **Textual features** processed with **LSTM layers**.
- **Structured sentiment features** (`TextBlob polarity`, `subjectivity`, `Vader sentiment`) processed via dense layers.  
- Both branches are concatenated to improve classification accuracy.

---

## 📂 Dataset

- Source: `final_feature_enriched_data.csv`
- Features used:
  - Cleaned text (`cleaned_text`)
  - Sentiment scores (`textblob_polarity`, `textblob_subjectivity`, `vader_sentiment`)
- Labels: `label` (encoded as binary)

---

## 👥 Contributors

- [**Shraddha**](https://github.com/Shraddha180407)
- [**Ashka**](https://github.com/Ashka05)  
- [**Shivani**](https://github.com/Shivani-sgh)
- [**Gauri**](https://github.com/Gauri097/Gauri097)


