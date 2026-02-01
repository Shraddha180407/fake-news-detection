import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# First-time setup for nltk
nltk.download('stopwords')
nltk.download('wordnet')

# Load the translated file
df = pd.read_csv("translated_dataset_eng.csv", header=None)
english_texts = df[1]  # Assuming English text is in column index 1

# Cleaning function
def clean_text(text):
    if pd.isnull(text):
        return ""
    # 1. Lowercase
    text = text.lower()
    # 2. Remove special characters and punctuation
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    # 3. Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    # 4. Remove stopwords
    stop_words = set(stopwords.words("english"))
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    # 5. Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized = [lemmatizer.lemmatize(word) for word in filtered_words]
    return " ".join(lemmatized)

# Apply the cleaning function
cleaned = english_texts.apply(clean_text)

# Insert cleaned data in next two empty columns
df[len(df.columns)] = cleaned
df[len(df.columns)] = cleaned

# Save back to cleaned_dataset.csv
df.to_csv("cleaned_dataset.csv", index=False, header=False)

print(" Cleaned data inserted into next two columns and saved as 'cleaned_dataset.csv'")
