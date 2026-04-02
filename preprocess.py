import re
from stopwords import STOPWORDS

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-ZÀ-ỹ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str):
    return text.split()

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

def preprocess_full(text: str):
    clean = clean_text(text)
    tokens = tokenize(clean)
    filtered = remove_stopwords(tokens)

    clean_text_final = " ".join(filtered)

    return clean_text_final, filtered