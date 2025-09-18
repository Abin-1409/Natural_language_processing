# CADL3: General NER and Structured Information Extraction
import spacy
import pandas as pd

# Load spaCy pre-trained model
nlp = spacy.load("en_core_web_sm")

# Sample dataset (unstructured text)
text = """
Elon Musk is the CEO of Tesla and SpaceX. Sundar Pichai is leading Google as CEO. 
Satya Nadella works at Microsoft Corporation. Apple was founded in Cupertino in 1976.
"""

# Apply NER
doc = nlp(text)

# Extract all entities (text + label)
entities = [(ent.text, ent.label_) for ent in doc.ents]

# Convert to DataFrame for clear representation
df = pd.DataFrame(entities, columns=["Entity", "Label"])

print("\n=== Extracted Named Entities (General) ===")
print(df.to_string(index=False))
