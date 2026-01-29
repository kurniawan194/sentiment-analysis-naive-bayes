import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

# Load cleaned data
df = pd.read_csv("data/dataset_clean.csv")

X = df['review_text']
y = df['sentiment']

# Vectorization
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model_naive_bayes.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model berhasil dilatih & disimpan.")
