# CADL1: Text Preprocessing
import nltk
import spacy
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download necessary resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Sample text corpus
text = "Natural Language Processing (NLP) is an exciting field of Artificial Intelligence. It helps computers understand human language!"

# Tokenization
tokens = word_tokenize(text)
print("Tokens:", tokens)

# Stopword Removal
stop_words = set(stopwords.words('english'))
filtered_tokens = [w for w in tokens if w.lower() not in stop_words]
print("After Stopword Removal:", filtered_tokens)

# Stemming
stemmer = PorterStemmer()
stems = [stemmer.stem(w) for w in filtered_tokens]
print("Stems:", stems)

# Lemmatization (using WordNet)
lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(w) for w in filtered_tokens]
print("Lemmas (WordNet):", lemmas)

# Lemmatization (using SpaCy for context-based lemmatization)
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
spacy_lemmas = [token.lemma_ for token in doc if not token.is_stop]
print("Lemmas (SpaCy):", spacy_lemmas)
