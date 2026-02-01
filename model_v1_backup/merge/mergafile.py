import pandas as pd
import numpy as np # To use np.nan for placeholders

# --- Step 1: Load Your Data ---
# It's a good practice to use descriptive variable names
df_non_english = pd.read_csv('merge/feature_enriched_non_eng_data.csv') # First file
df_english = pd.read_csv('merge/feature_enriched_data.csv')       # Second file

print("--- Initial State ---")
print(f"Non-English file shape: {df_non_english.shape}")
print(f"English file shape: {df_english.shape}\n")


# --- Step 2: Standardize the Columns ---

# Rename 'Label' in the non-English file to match the English file's 'label'
df_non_english.rename(columns={'Label': 'label'}, inplace=True)

# Add missing metadata columns to the non-English file with placeholder values
df_non_english['title'] = np.nan
df_non_english['date'] = pd.NaT # Use NaT for missing dates

# The English file already has a 'language' column from the NLP step.
# If not, you could add it like this:
df_english['Language'] = 'english'

# Define the final, unified list of columns you want to keep
final_columns = [
    'title',
    'date',
    'label',
    'Language',
    'cleaned_text',
    'textblob_polarity',
    'textblob_subjectivity',
    'vader_sentiment',
    'tfidf_keywords',
    'persons',
    'organizations',
    'locations'
]

# Ensure both dataframes have exactly these columns in this order
df_non_english_aligned = df_non_english[final_columns]
df_english_aligned = df_english[final_columns]


# --- Step 3: Combine the DataFrames ---
final_df = pd.concat([df_non_english_aligned, df_english_aligned], ignore_index=True)

print("--- Final Combined DataFrame ---")
print(f"Combined shape: {final_df.shape}\n")


# --- Step 4: Verify Your Final DataFrame ---
print("DataFrame Info:")
final_df.info()

print("\nMissing Values Count:")
print(final_df.isnull().sum())

# Optional: Save the final, unified dataset to a new CSV
final_df.to_csv('merge/final_feature_enriched_data.csv', index=False)