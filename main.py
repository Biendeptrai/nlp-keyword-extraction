from preprocess import preprocess_full
from utils import load_json, save_json
from tfidf import compute_idf, extract_keywords_tfidf

def main():
    # =========================
    # 1. Load dữ liệu
    # =========================
    data = load_json("data/jobs.json")

    all_tokens = []
    processed_jobs = []

    # =========================
    # 2. Preprocess toàn bộ document
    # =========================
    for job in data:
        job_id = job["job_id"]
        text = job["main_content"]

        clean_text, tokens = preprocess_full(text)

        all_tokens.append(tokens)

        processed_jobs.append({
            "job_id": job_id,
            "clean_text": clean_text,
            "tokens": tokens
        })

    # =========================
    # 3. Tính IDF (toàn bộ dataset)
    # =========================
    idf = compute_idf(all_tokens)

    # 👉 DEBUG (có thể comment lại nếu không cần)
    # print("IDF:", idf)

    results = []

    # =========================
    # 4. Tính TF-IDF cho từng job
    # =========================
    for job in processed_jobs:
        keywords = extract_keywords_tfidf(job["tokens"], idf, top_n=10)

        results.append({
            "job_id": job["job_id"],
            "clean_text": job["clean_text"],
            "keywords": keywords
        })

    # =========================
    # 5. Lưu kết quả
    # =========================
    save_json(results, "data/keywords_output.json")

    print("✅ DONE (TF-IDF)\n")

    # =========================
    # 6. In ra terminal (format đẹp)
    # =========================
    for item in results:
        print("===================================")
        print("JOB:", item["job_id"])
        print("CLEAN TEXT:", item["clean_text"])
        print("KEYWORDS:")

        rank = 1
        for kw in item["keywords"]:
            # 👉 format 4 số thập phân (tránh 0.0)
            print(f"{rank}. {kw['keyword']} ({kw['score']:.4f})")
            rank += 1

        print()


# =========================
# RUN
# =========================
if __name__ == "__main__":
    main()