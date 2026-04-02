from collections import Counter

# =========================
# Danh sách từ không nên xuất hiện trong keyword
# =========================
INVALID_WORDS = {
    "tốt", "có", "cần", "được", "làm", "biết", "yêu", "cầu",
    "này", "kia", "đó"
}

# =========================
# Tạo n-grams
# =========================
def generate_ngrams(tokens, n=2):
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


# =========================
# Kiểm tra keyword hợp lệ
# =========================
def is_valid_unigram(word):
    # bỏ từ quá ngắn hoặc vô nghĩa
    if len(word) < 3:
        return False
    if word in INVALID_WORDS:
        return False
    return True


def is_valid_bigram(phrase):
    words = phrase.split()

    # phải đủ 2 từ
    if len(words) != 2:
        return False

    w1, w2 = words

    # bỏ từ quá ngắn
    if len(w1) < 2 or len(w2) < 2:
        return False

    # ❌ loại từ vô nghĩa
    if w1 in INVALID_WORDS or w2 in INVALID_WORDS:
        return False

    return True


# =========================
# Trích xuất keywords
# =========================
def extract_keywords(tokens, top_n=10):
    unigram_counter = Counter(tokens)
    bigram_counter = Counter(generate_ngrams(tokens, 2))

    combined = {}

    # 🔹 xử lý unigram
    for word, freq in unigram_counter.items():
        if is_valid_unigram(word):
            combined[word] = freq

    # 🔹 xử lý bigram (ưu tiên hơn)
    for phrase, freq in bigram_counter.items():
        if is_valid_bigram(phrase):
            combined[phrase] = combined.get(phrase, 0) + freq * 2  # tăng trọng số

    # 🔹 sắp xếp theo điểm giảm dần
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)

    # 🔹 loại trùng ý nghĩa (ưu tiên cụm từ)
    final_results = []
    used_words = set()

    for k, s in ranked:
        words = k.split()

        # bỏ nếu unigram đã nằm trong bigram
        if any(w in used_words for w in words):
            continue

        final_results.append({
            "keyword": k,
            "score": round(s, 3)
        })

        for w in words:
            used_words.add(w)

        if len(final_results) >= top_n:
            break

    return final_results