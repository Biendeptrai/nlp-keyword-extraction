import math
from collections import Counter

# =========================
# Tính TF (Term Frequency)
# =========================
def compute_tf(tokens):
    total = len(tokens)

    if total == 0:
        return {}

    counter = Counter(tokens)

    tf = {}
    for word, count in counter.items():
        tf[word] = count / total

    return tf


# =========================
# Tính IDF (Inverse Document Frequency)
# =========================
def compute_idf(docs):
    N = len(docs)
    doc_count = {}

    # Đếm số document chứa từ
    for tokens in docs:
        for word in set(tokens):
            doc_count[word] = doc_count.get(word, 0) + 1

    idf = {}

    # ✅ Công thức chuẩn (không bị 0 hoặc âm)
    for word, count in doc_count.items():
        idf[word] = math.log((1 + N) / (1 + count)) + 1

    return idf


# =========================
# Tính TF-IDF
# =========================
def compute_tfidf(tokens, idf):
    tf = compute_tf(tokens)

    tfidf = {}
    for word, tf_value in tf.items():
        tfidf[word] = tf_value * idf.get(word, 0)

    return tfidf


# =========================
# Lọc keyword hợp lệ
# =========================
def is_valid_keyword(word):
    return len(word) >= 3


# =========================
# Lấy keyword
# =========================
def extract_keywords_tfidf(tokens, idf, top_n=10):
    tfidf = compute_tfidf(tokens, idf)

    # lọc từ rác
    filtered = {
        k: v for k, v in tfidf.items()
        if is_valid_keyword(k)
    }

    # sắp xếp giảm dần
    ranked = sorted(filtered.items(), key=lambda x: x[1], reverse=True)

    # lấy top N
    return [
        {"keyword": k, "score": round(v, 4)}
        for k, v in ranked[:top_n]
    ]