
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import time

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

# 2. Create local vector index
print("Creating vector index...")

vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)

print("Vector index created!")

# 3. Questions
questions = [
    ("wfh rules?", 0),
    ("notice period?", 1),
    ("casual leave?", 2),
    ("employee ID?", 3),
    ("HR101?", 4),
    ("expense submission?", 5),
    ("medical benefits?", 6),
    ("resignation process?", 7),
    ("flexible hours?", 8),
    ("appraisal date?", 9)
]

# 4. Query rewriting
def rewrite_query(question):

    word = question.replace("?", "").strip()

    return [
        "What are the rules for " + word,
        "Explain the company policy about " + word,
        "What are the requirements for " + word
    ]

# 5. Search function
def search(question):

    q_vector = vectorizer.transform([question])

    scores = (doc_vectors @ q_vector.T).toarray().flatten()

    return np.argsort(scores)[::-1][:3]

# 6. RRF
def rrf(rankings, k=60):

    scores = {}

    for ranking in rankings:

        for rank, doc_id in enumerate(ranking, start=1):

            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)

# 7. Normal retrieval
def normal_search(question):
    return search(question)

# 8. Rewriting retrieval
def rewrite_search(question):

    rewrites = rewrite_query(question)

    all_questions = [question] + rewrites

    rankings = []

    for q in all_questions:
        rankings.append(search(q))

    return rrf(rankings)[:3]

# 9. Compare
normal_hits = 0
rewrite_hits = 0

start = time.time()

for question, correct_id in questions:

    if correct_id in normal_search(question):
        normal_hits += 1

normal_time = time.time() - start

start = time.time()

for question, correct_id in questions:

    if correct_id in rewrite_search(question):
        rewrite_hits += 1

rewrite_time = time.time() - start

# 10. Results
print("\n========== TASK 3 RESULTS ==========")

print("Without rewriting Hit@3:", normal_hits / 10)

print("With rewriting Hit@3:", rewrite_hits / 10)

print("Normal latency:", round(normal_time, 4), "seconds")

print("Rewrite latency:", round(rewrite_time, 4), "seconds")

print("Extra latency:", round(rewrite_time - normal_time, 4), "seconds")

