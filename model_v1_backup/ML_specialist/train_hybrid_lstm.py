import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout, Concatenate
from tensorflow.keras.callbacks import EarlyStopping

# 1. Load dataset
df = pd.read_csv("final_feature_enriched_data.csv")

# 2. Use cleaned_text directly (cleaned_title not present)
df['combined_text'] = df['cleaned_text'].fillna('')

# 3. Encode labels
label_encoder = LabelEncoder()
df['encoded_label'] = label_encoder.fit_transform(df['label'])

# 4. Structured features to include
feature_cols = ['textblob_polarity', 'textblob_subjectivity', 'vader_sentiment']
df.dropna(subset=['combined_text'] + feature_cols, inplace=True)

# 4.5 . fuzzy fake score feature
def compute_fuzzy_fake_score(row):
    polarity = row['textblob_polarity']
    subjectivity = row['textblob_subjectivity']
    vader = row['vader_sentiment']

    # Simple fuzzy logic-based rules
    if polarity < -0.3 and subjectivity > 0.6 and vader < -0.2:
        return 0.9  # Highly suspicious
    elif polarity < 0 and vader < 0:
        return 0.7  # Likely suspicious
    elif polarity > 0.2 and vader > 0.2:
        return 0.1  # Likely real
    else:
        return 0.5  # Uncertain

df['fuzzy_fake_score'] = df.apply(compute_fuzzy_fake_score, axis=1)

# Update feature columns to include fuzzy logic
feature_cols = ['textblob_polarity', 'textblob_subjectivity', 'vader_sentiment', 'fuzzy_fake_score']

# 5. Train/Test split
X_text = df['combined_text']
X_structured = df[feature_cols]
y = df['encoded_label']

X_text_train, X_text_test, X_structured_train, X_structured_test, y_train, y_test = train_test_split(
    X_text, X_structured, y, test_size=0.3, random_state=42
)

# 6. Tokenize text
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(X_text_train)
max_length = 200

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_text_train), maxlen=max_length, padding='post')
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_text_test), maxlen=max_length, padding='post')

# 7. Scale structured features
scaler = StandardScaler()
X_structured_train_scaled = scaler.fit_transform(X_structured_train)
X_structured_test_scaled = scaler.transform(X_structured_test)

# 8. Define hybrid model

# Text input branch
text_input = Input(shape=(max_length,), name="text_input")
x1 = Embedding(input_dim=10000, output_dim=128)(text_input)
x1 = LSTM(64)(x1)
x1 = Dropout(0.3)(x1)

# Structured input branch
struct_input = Input(shape=(X_structured_train_scaled.shape[1],), name="struct_input")
x2 = Dense(32, activation='relu')(struct_input)
x2 = Dropout(0.2)(x2)

# Merge branches
merged = Concatenate()([x1, x2])
x = Dense(32, activation='relu')(merged)
x = Dropout(0.2)(x)
output = Dense(1, activation='sigmoid')(x)

# Build model
model = Model(inputs=[text_input, struct_input], outputs=output)
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 9. Train the model
early_stop = EarlyStopping(monitor='val_loss', patience=3)
model.fit(
    [X_train_seq, X_structured_train_scaled], y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# 10. Predict
y_pred_prob = model.predict([X_test_seq, X_structured_test_scaled]).flatten()
y_pred_label = (y_pred_prob >= 0.5).astype(int)

# 10.5 fuzzy interpretation
def interpret_prediction(prob):
    if prob >= 0.85:
        return "Highly Fake"
    elif prob >= 0.65:
        return "Possibly Fake"
    elif prob >= 0.4:
        return "Uncertain"
    elif prob >= 0.2:
        return "Possibly Real"
    else:
        return "Highly Real"

# 11. Save predictions
df_test = df.loc[X_text_test.index].copy()
df_test["predicted_label"] = y_pred_label
df_test["score_probability"] = y_pred_prob
df_test["fuzzy_interpretation"] = df_test["score_probability"].apply(interpret_prediction)


# Final output columns (if available)
final_columns = [
    col for col in [
        "title", "date", "label", "Language", "cleaned_text",
        "textblob_polarity", "textblob_subjectivity", "vader_sentiment", "fuzzy_fake_score",
        "tfidf_keywords", "persons", "organizations", "locations",
        "predicted_label", "score_probability","fuzzy_interpretation"
    ] if col in df_test.columns
]

df_test[final_columns].to_csv("hybrid_lstm_predictions.csv", index=False)
print("✅ Saved final predictions to hybrid_lstm_predictions.csv")