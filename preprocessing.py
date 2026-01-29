import pandas as pd
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Load dataset
df = pd.read_csv("data/dataset_sentimen.csv")

# Case folding
df['review_text'] = df['review_text'].str.lower()

# Cleaning text
def clean_text(text):
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df['review_text'] = df['review_text'].apply(clean_text)

# Stopword removal
stop_factory = StopWordRemoverFactory()
stopwords = stop_factory.get_stop_words()

def remove_stopwords(text):
    return " ".join(word for word in text.split() if word not in stopwords)

df['review_text'] = df['review_text'].apply(remove_stopwords)

# Stemming
stem_factory = StemmerFactory()
stemmer = stem_factory.create_stemmer()

df['review_text'] = df['review_text'].apply(stemmer.stem)

# Save cleaned data
df.to_csv("data/dataset_clean.csv", index=False)

print("Preprocessing selesai.")
