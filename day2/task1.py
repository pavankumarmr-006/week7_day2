
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Sample documents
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

# 2. Create BM25 index
tokenized_docs = [doc.lower().split() for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

# 3. Create vector index
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_vectors = model.encode(documents)

# 4. BM25 search
def bm25_search(question):
    tokens = question.lower().split()
    scores = bm25.get_scores(tokens)
    return np.argsort(scores)[::-1][:3]

# 5. Vector search
def vector_search(question):
    q_vector = model.encode([question])[0]

    scores = np.dot(doc_vectors, q_vector) / (
        np.linalg.norm(doc_vectors, axis=1) *
        np.linalg.norm(q_vector)
    )

    return np.argsort(scores)[::-1][:3]

# 6. Test questions and correct document IDs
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

# 7. Compare results
bm25_hits = 0
vector_hits = 0

print("\nTASK 1: BM25 vs VECTOR SEARCH")
print("-" * 75)
print(f"{'Question':48} {'BM25 Hit':10} {'Vector Hit'}")
print("-" * 75)

for question, correct_id in questions:

    b_results = bm25_search(question)
    v_results = vector_search(question)

    b_hit = correct_id in b_results
    v_hit = correct_id in v_results

    bm25_hits += b_hit
    vector_hits += v_hit

    print(f"{question:48} {str(b_hit):10} {v_hit}")

print("-" * 75)

print("BM25 Hit@3:", bm25_hits / 12)
print("Vector Hit@3:", vector_hits / 12)

# 8. Explanation
print("\nEXPLANATION:")
print("1. BM25 works well with exact keywords and policy codes.")
print("2. Vector search understands meaning and similar words.")
print("3. BM25 may fail when users use synonyms.")
print("4. Vector search may fail with exact numbers or codes.")
