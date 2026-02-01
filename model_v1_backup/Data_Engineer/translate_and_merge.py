import pandas as pd
from googletrans import Translator
from tqdm import tqdm
import time
import glob

# ----------------------------- #
#  PART 1: TRANSLATION CHUNKING
# ----------------------------- #

# Initialize translator
translator = Translator()

# Setup tqdm for pandas
tqdm.pandas()

# Define function to split & translate long text
def translate_large_text(text, src='fr', dest='en'):
    max_chars = 5000
    translated = ''
    
    if pd.isna(text):
        return ''
    
    while len(text) > 0:
        if len(text) > max_chars:
            split_index = text[:max_chars].rfind(' ')
            if split_index == -1:
                split_index = max_chars
        else:
            split_index = len(text)

        chunk = text[:split_index]
        text = text[split_index:]

        try:
            translated_chunk = translator.translate(chunk, src=src, dest=dest).text
            translated += translated_chunk + " "
            time.sleep(1)  # Adjust if getting blocked
        except Exception as e:
            print(f" Error translating chunk starting with: '{chunk[:30]}...' \nError: {e}")
            translated += "[ERROR CHUNK] "
            time.sleep(2)

    return translated.strip()

# 🔹 Load full cleaned French dataset
df = pd.read_csv("dataset_fre.csv")
print(f" Total articles in dataset_fre: {len(df)}")

# 🔹 Process in chunks of 300
chunk_size = 300

for i in range(0, len(df), chunk_size):
    chunk_df = df.iloc[i:i+chunk_size].copy()
    print(f"\n🔄 Translating rows {i} to {i+len(chunk_df)-1}")

    # Translate with progress bar and replace French columns with English
    chunk_df['title'] = chunk_df['title'].progress_apply(lambda x: translate_large_text(str(x), src='fr', dest='en'))
    chunk_df['text'] = chunk_df['text'].progress_apply(lambda x: translate_large_text(str(x), src='fr', dest='en'))

    # Save each chunk with English output file naming
    output_filename = f"translated_dataset_eng_chunk_{i}_{i+len(chunk_df)-1}.csv"
    chunk_df.to_csv(output_filename, index=False)
    print(f" Saved chunk to {output_filename}")

print("\n All chunks translated and saved successfully as translated_dataset_eng_chunk files.")

# ----------------------------- #
#  PART 2: MERGING CHUNKS BACK
# ----------------------------- #

# Get all chunk files matching your pattern
file_list = glob.glob("translated_dataset_eng_chunk_*.csv")

# Sort files in order (important for correct row order)
file_list.sort()

print(f"\n Files to be merged ({len(file_list)} files):")
for file in file_list:
    print(f" - {file}")

# Merge all into one dataframe
df_list = [pd.read_csv(file) for file in file_list]
merged_df = pd.concat(df_list, ignore_index=True)

# Save to final merged CSV
merged_df.to_csv("translated_dataset_eng.csv", index=False)
print("\n Successfully merged all chunks into 'translated_dataset_eng.csv'. French text has been replaced with English translations.")
