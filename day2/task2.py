
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Documents
documents = [
    "WFH policy allows employees to work from home two days per week.",
    "The notice period for employees is 30 days.",
    "Leave policy allows 12 casual leaves per year.",
    "Employee ID policy requires a valid company identification card.",
    "HR policy code HR101 explains employee attendance rules.",
    "Employees must submit travel expenses within 7 days.",
    "The company provides medical insurance to all full-time employees.",
    "The resignation process requires manager approval.",
    "Employees can request flexible working hours.",
    "The annual performance review happens in December.",
    "Maternity leave is available for eligible employees.",
    "Employees must inform HR before taking extended leave."
]

# 2. Build BM25
tokenized_docs = [doc.lower().split() for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

# 3. Build vector index
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_vectors = model.encode(documents)

# 4. BM25 search
def bm25_search(question):
    scores = bm25.get_scores(question.lower().split())
    return np.argsort(scores)[::-1][:3]

# 5. Vector search
def vector_search(question):
    q_vector = model.encode([question])[0]

    scores = np.dot(doc_vectors, q_vector) / (
        np.linalg.norm(doc_vectors, axis=1) *
        np.linalg.norm(q_vector)
    )

    return np.argsort(scores)[::-1][:3]

# 6. RRF function
def rrf(rankings, k=60, weight=0.5):

    scores = {}

    weights = [weight, 1 - weight]

    for ranking, w in zip(rankings, weights):

        for rank, doc_id in enumerate(ranking, start=1):

            scores[doc_id] = scores.get(doc_id, 0) + (
                w / (k + rank)
            )

    return sorted(scores, key=scores.get, reverse=True)

# 7. Hybrid search
def hybrid_search(question, weight=0.5):

    b_results = bm25_search(question)
    v_results = vector_search(question)

    rankings = [b_results, v_results]

    results = rrf(rankings, k=60, weight=weight)

    return results[:3]

# 8. Questions
questions = [
    ("What is HR101?", 4),
    ("How many days is notice period?", 1),
    ("How many casual leaves?", 2),
    ("What is employee ID requirement?", 3),
    ("When to submit travel expenses?", 5),
    ("When is performance review?", 9),
    ("Can employees work remotely?", 0),
    ("What happens when an employee resigns?", 7),
    ("Can workers choose working hours?", 8),
    ("What healthcare benefits are provided?", 6),
    ("What leave is available for mothers?", 10),
    ("Who should be informed before long leave?", 11)
]

# 9. Compare different weights
print("\nTASK 2: HYBRID SEARCH WITH RRF")

for weight in [0.3, 0.5, 0.7]:

    hits = 0

    for question, correct_id in questions:

        results = hybrid_search(question, weight)

        if correct_id in results:
            hits += 1

    print("\nWeight:", weight)
    print("Hybrid Hit@3:", hits / 12)

# 10. Compare all three methods
bm25_hits = 0
vector_hits = 0
hybrid_hits = 0

for question, correct_id in questions:

    if correct_id in bm25_search(question):
        bm25_hits += 1

    if correct_id in vector_search(question):
        vector_hits += 1

    if correct_id in hybrid_search(question, 0.5):
        hybrid_hits += 1

print("\nFINAL COMPARISON")
print("BM25 Hit@3:", bm25_hits / 12)
print("Vector Hit@3:", vector_hits / 12)
print("Hybrid Hit@3:", hybrid_hits / 12)

print("\nDefault weight = 0.5")
print("Reason: Both retrievers get equal importance.")
