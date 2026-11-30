import json
import math
import os
import re

# التأكد من مسار ملف الـ JSON بجانب السكريبت
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "positional_index.json")
INFO_PATH = os.path.join(BASE_DIR, "dataset_info.json")

def natural_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]

# أسماء المتغيرات اللي بتتحسب من الـ index (بتتملي في load_index)
positional_index = {}
dataset_folder = ""
N = 0
doc_ids = []
terms = []
raw_tf = {}
df = {}
idf = {}
weighted_tf = {}
tf_idf = {}
doc_lengths = {}
norm_tf_idf = {}

def load_index():
    """بتقرا positional_index.json وتحسب كل المصفوفات من الأول (الـ GUI بتناديها بعد Rebuild)"""
    global positional_index, dataset_folder, N, doc_ids, terms
    global raw_tf, df, idf, weighted_tf, tf_idf, doc_lengths, norm_tf_idf

    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        positional_index = json.load(f)

    # أسماء المستندات وعددها من dataset_info.json، ولو مش موجود نجيبها من الـ index نفسه
    dataset_folder = ""
    doc_ids = []
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
        dataset_folder = info.get("folder", "")
        doc_ids = info.get("doc_ids", [])
    if not doc_ids:
        found = set()
        for postings in positional_index.values():
            found.update(postings.keys())
        doc_ids = sorted(found, key=natural_key)

    N = len(doc_ids)
    terms = sorted(positional_index.keys())

    # 2. حساب Raw TF
    raw_tf = {term: {d: len(positional_index[term].get(d, [])) for d in doc_ids} for term in terms}

    # 3. حساب DF و IDF
    df = {term: len(positional_index[term]) for term in terms}
    idf = {term: math.log10(N / df[term]) for term in terms}

    # 4. حساب Weighted TF
    weighted_tf = {
        term: {d: (1 + math.log10(raw_tf[term][d]) if raw_tf[term][d] > 0 else 0.0) for d in doc_ids}
        for term in terms
    }

    # 5. حساب TF-IDF
    tf_idf = {
        term: {d: weighted_tf[term][d] * idf[term] for d in doc_ids}
        for term in terms
    }

    # 6. التطبيع (Normalized TF-IDF)
    doc_lengths = {
        d: math.sqrt(sum(tf_idf[term][d] ** 2 for term in terms))
        for d in doc_ids
    }

    norm_tf_idf = {
        term: {d: (tf_idf[term][d] / doc_lengths[d] if doc_lengths[d] > 0 else 0.0) for d in doc_ids}
        for term in terms
    }

load_index()

# 7. تنفيذ Phrase Query
def phrase_query(phrase):
    q_terms = phrase.strip().lower().split()
    if not q_terms:
        return {}
    first_term = q_terms[0]
    if first_term not in positional_index:
        return {}
    
    matched_docs = {}
    for doc_id, positions in positional_index[first_term].items():
        valid_starts = []
        for start_pos in positions:
            match = True
            for offset in range(1, len(q_terms)):
                next_term = q_terms[offset]
                if next_term not in positional_index or (start_pos + offset) not in positional_index[next_term].get(doc_id, []):
                    match = False
                    break
            if match:
                valid_starts.append(start_pos)
        if valid_starts:
            matched_docs[doc_id] = valid_starts
    return matched_docs

# 8. حساب التشابه والترتيب
def compute_similarity_and_rank(query_text, candidate_docs, verbose=False):
    q_tokens = query_text.lower().split()
    q_tf = {}
    for t in q_tokens:
        q_tf[t] = q_tf.get(t, 0) + 1
        
    q_wtf = {}
    q_tfidf = {}
    for t, count in q_tf.items():
        if t in idf:
            w_tf = 1 + math.log10(count)
            q_wtf[t] = w_tf
            q_tfidf[t] = w_tf * idf[t]
        else:
            q_wtf[t] = 0.0
            q_tfidf[t] = 0.0
            
    q_len = math.sqrt(sum(val ** 2 for val in q_tfidf.values()))
    q_norm = {t: (val / q_len if q_len > 0 else 0.0) for t, val in q_tfidf.items()}
    
    if verbose:
        print(f"  Query Vector Length = {q_len:.6f}")
        print(f"  {'Query term':<14} | {'Weighted TF':<12} | {'Query TF-IDF':<13} | {'Normalized query weight'}")
        print("  " + "-" * 68)
        for t in q_tf:
            print(f"  {t:<14} | {q_wtf[t]:<12.4f} | {q_tfidf[t]:<13.4f} | {q_norm[t]:.4f}")
    
    scores = {}
    for d in candidate_docs:
        sim = sum(q_norm[t] * norm_tf_idf[t][d] for t in q_norm if t in norm_tf_idf)
        scores[d] = sim
        
    ranked = sorted(scores.items(), key=lambda x: (-x[1], natural_key(x[0])))
    return q_len, q_norm, ranked

# ==========================================================
# دالة موحدة للـ GUI تفهم Phrase و AND و AND NOT
# ==========================================================
def search_for_gui(raw_query, mode="Auto"):
    # mode: Auto (يتعرف على النوع من الجملة) أو Phrase أو AND أو AND NOT
    query = raw_query.strip()
    if not query:
        return "Empty", [], {}

    if mode == "Phrase":
        query = query.replace(" AND NOT ", " ").replace(" AND ", " ")
    elif mode == "AND" and " AND " not in query:
        return "AND mode needs ' AND ' between two parts", [], {}
    elif mode == "AND NOT" and " AND NOT " not in query:
        return "AND NOT mode needs ' AND NOT ' between two parts", [], {}
    elif mode == "AND" and " AND NOT " in query:
        return "AND mode: remove 'NOT' (use AND NOT mode instead)", [], {}

    # حالة 1: AND NOT
    if " AND NOT " in query:
        parts = query.split(" AND NOT ", 1)
        p1, p2 = parts[0].strip(), parts[1].strip()
        m1 = phrase_query(p1)
        m2 = phrase_query(p2)
        candidates = sorted(list(set(m1.keys()) - set(m2.keys())), key=lambda x: natural_key(x))
        _, _, ranked = compute_similarity_and_rank(p1, candidates, verbose=False)
        positions_info = {d: f"Starts at {m1[d]}" for d in candidates}
        return "Boolean (AND NOT)", ranked, positions_info

    # حالة 2: AND
    elif " AND " in query:
        parts = [p.strip() for p in query.split(" AND ") if p.strip()]
        matches_list = [phrase_query(p) for p in parts]
        common_docs = set(matches_list[0].keys())
        for m in matches_list[1:]:
            common_docs = common_docs.intersection(set(m.keys()))
        candidates = sorted(list(common_docs), key=lambda x: natural_key(x))
        combined_text = " ".join(parts)
        _, _, ranked = compute_similarity_and_rank(combined_text, candidates, verbose=False)
        positions_info = {
            d: " | ".join([f"'{parts[i]}': {matches_list[i][d]}" for i in range(len(parts))])
            for d in candidates
        }
        return "Boolean (AND)", ranked, positions_info

    # حالة 3: Phrase Query عادي
    else:
        matches = phrase_query(query)
        candidates = list(matches.keys())
        _, _, ranked = compute_similarity_and_rank(query, candidates, verbose=False)
        q_len_words = len(query.split())
        positions_info = {
            d: ", ".join([f"{s}-{s + q_len_words - 1}" for s in starts])
            for d, starts in matches.items()
        }
        return "Phrase Query", ranked, positions_info


# --- الجزء ده يشتغل فقط لو شغلت الملف ده لوحده في التيرمينال ---
if __name__ == "__main__":
    def print_matrix(title, matrix):
        print(f"\n{'='*25} {title} {'='*25}")
        header = f"{'Term':<14}" + "".join([f"{d:>8}" for d in doc_ids])
        print(header)
        print("-" * len(header))
        for term in terms:
            row = f"{term:<14}" + "".join([f"{matrix[term][d]:>8.4f}" if matrix[term][d] != 0 else f"{'0':>8}" for d in doc_ids])
            print(row)

    print_matrix("Raw TF Matrix", raw_tf)
    print_matrix("Weighted TF Matrix", weighted_tf)
    print_matrix("TF-IDF Matrix", tf_idf)
    print_matrix("Normalized TF-IDF Matrix", norm_tf_idf)

    print("\n" + "="*65)
    print("QUERY RESULTS & RANKINGS")
    print("="*65)

    for q in ["machine learning", "data science", "machine learning AND data science", "machine learning AND NOT data science"]:
        q_type, ranked, pos_info = search_for_gui(q)
        print(f"\n[{q_type}] Query: '{q}'")
        for d, score in ranked:
            print(f"  {d:<5} | Score: {score:.4f} | Positions: {pos_info.get(d, '')}")
    # بعد الأمثلة نقدر نكتب أي query بنفسنا (سيب السطر فاضي واضغط Enter عشان تخرج)
    print("\n" + "="*65)
    print("Type your own query (term, phrase, AND, AND NOT). Empty line to exit.")
    while True:
        try:
            q = input("\nQuery> ").strip()
        except EOFError:
            break
        if q == "":
            break
        q_type, ranked, pos_info = search_for_gui(q)
        print(f"[{q_type}] Query: '{q}'")
        if not ranked:
            print("  No matching documents.")
        for d, score in ranked:
            print(f"  {d:<5} | Score: {score:.4f} | Positions: {pos_info.get(d, '')}")
