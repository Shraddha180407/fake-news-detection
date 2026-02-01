from rdflib import Graph, Literal, RDF, URIRef, Namespace
import pandas as pd

# Step 1: Load CSV file
df = pd.read_csv("Ontology & Web Output/hybrid_lstm_predictions.csv")

# Step 2: Load existing ontology file (.owl)
g = Graph()
g.parse("Ontology & Web Output/fake_news.owl", format="xml")

# Step 3: Define the ontology namespace
EX = Namespace("http://example.org/fakeNews#")
g.bind("ex", EX)

# Step 4: Function to safely get a value or empty string
def safe_get(row, column):
    return str(row[column]) if column in row and pd.notna(row[column]) else ""

# Step 5: Function to add each article to the ontology
def add_article(row):
    title = safe_get(row, "title")
    if title.strip() == "":
        return  # skip articles without a title (can't create URI)

    # Generate unique URI for the article
    title_id = title.replace(" ", "_").replace("/", "_").replace("?", "").replace(":", "")
    article_uri = URIRef(EX[title_id])

    g.add((article_uri, RDF.type, EX.Article))
    g.add((article_uri, EX.hasTitle, Literal(title)))
    g.add((article_uri, EX.hasAuthor, Literal(safe_get(row, "author"))))
    g.add((article_uri, EX.hasDate, Literal(safe_get(row, "date"))))
    g.add((article_uri, EX.hasPolarity, Literal(safe_get(row, "textblob_polarity"))))
    g.add((article_uri, EX.hasSubjectivity, Literal(safe_get(row, "textblob_subjectivity"))))
    g.add((article_uri, EX.hasVADERSentiment, Literal(safe_get(row, "vader_sentiment"))))
    g.add((article_uri, EX.hasKeywords, Literal(safe_get(row, "tfidf_keywords"))))
    g.add((article_uri, EX.mentionsPeople, Literal(safe_get(row, "persons"))))
    g.add((article_uri, EX.mentionsOrgs, Literal(safe_get(row, "organizations"))))
    g.add((article_uri, EX.mentionsPlaces, Literal(safe_get(row, "locations"))))

    # Handle label column – expects values like "real" or "fake"
    label = safe_get(row, "label").strip().lower()
    if label == "fake":
        g.add((article_uri, RDF.type, EX.FakeNews))
    elif label == "real":
        g.add((article_uri, RDF.type, EX.RealNews))

# Step 6: Add all rows to ontology
for _, row in df.iterrows():
    add_article(row)

# Step 7: Save updated ontology
g.serialize("Ontology & Web Output/updated_fake_news.owl", format="xml")
print("✅ Ontology updated and saved as updated_fake_news.owl")
