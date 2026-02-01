# Import required libraries
import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the dataset (make sure to change the path if needed)
usecols = ['Translated title','Translated text','date','source','author','category']
df = pd.read_csv("Data_Engineer/translated_dataset_eng.csv", usecols=usecols)  # type: ignore

# Remove rows with missing title or text
df.dropna(subset=['title', 'text'], inplace=True)

# -------------------- Sentiment Analysis --------------------

# TextBlob: gives polarity (-1 to 1) and subjectivity (0 to 1)
def get_textblob_polarity(x):
    return TextBlob(str(x)).sentiment.polarity  # type: ignore

def get_textblob_subjectivity(x):
    return TextBlob(str(x)).sentiment.subjectivity  # type: ignore

df['textblob_polarity'] = df['Translated text'].apply(get_textblob_polarity)  # type: ignore
df['textblob_subjectivity'] = df['Translated text'].apply(get_textblob_subjectivity)  # type: ignore

# VADER: handles news-style and social media text better
vader = SentimentIntensityAnalyzer()
def get_vader_sentiment(x):
    return vader.polarity_scores(str(x))['compound']
df['vader_sentiment'] = df['Translated text'].apply(get_vader_sentiment)  # type: ignore

# -------------------- TF-IDF Keywords --------------------

# Extract top 10 keywords per article using TF-IDF
tfidf = TfidfVectorizer(max_features=10, stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Translated text'])
keywords = tfidf.inverse_transform(tfidf_matrix)
df['tfidf_keywords'] = [' '.join(words) for words in keywords]

# -------------------- Named Entity Recognition (NER) --------------------

# Load spaCy language model
nlp = spacy.load("en_core_web_sm")

def extract_entities(text):
    doc = nlp(str(text))
    people = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    places = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC"]]
    return pd.Series([', '.join(people), ', '.join(orgs), ', '.join(places)])

# Apply NER to each article and store results in new columns
df[['persons', 'organizations', 'locations']] = df['Translated text'].apply(extract_entities)  # type: ignore

# -------------------- Save the Final Dataset --------------------

df.to_csv("feature_enriched_data1.csv", index=False)
print("Exported: feature_enriched_data1.csv")