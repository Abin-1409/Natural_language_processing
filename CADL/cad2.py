# CADL2: Feature Extraction (BoW and TF-IDF)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pandas as pd

# Sample dataset
corpus = [
    "I love watching movies",
    "Movies are a great source of entertainment",
    "I enjoy reading books more than watching movies"
]

# ---------------- Bag-of-Words Representation ----------------
vectorizer = CountVectorizer()
X_bow = vectorizer.fit_transform(corpus)

# Convert to DataFrame for clear representation
df_bow = pd.DataFrame(X_bow.toarray(), columns=vectorizer.get_feature_names_out())
print("\n=== Bag of Words (BoW) Representation ===")
print(df_bow)

# ---------------- TF-IDF Representation ----------------
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(corpus)

# Convert to DataFrame for clear representation
df_tfidf = pd.DataFrame(X_tfidf.toarray(), columns=tfidf.get_feature_names_out())
print("\n=== TF-IDF Representation ===")
print(df_tfidf.round(3))  # Rounded for readability
