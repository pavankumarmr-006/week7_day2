
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Documents
documents = [
    "Employees can work from home two days per week.",
    "Notice period is 30 days.",
    "Employees get 12 casual leaves per year.",
    "Employee must have company ID card.",
    "HR101 explains attendance rules.",
    "Travel expenses must be submitted within 7 days.",
    "Company provides medical insurance.",
    "Resignation requires manager approval.",
    "Employees can request flexible working hours.",
    "Annual performance review happens in December."
]

# Create vector index
model = TfidfVectorizer()
doc_vectors = model.fit_transform(documents)

# Questions and correct document IDs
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

# Search function
def search(query):
    vector = model.transform([query])
    scores = (doc_vectors @ vector.T).toarray().flatten()
    return np.argsort(scores)[::-1][:3]

# Generate hypothetical answer
def hyde(question):
    return "Company policy information about " + question

# Compare results
raw_hits = 0
hyde_hits = 0

for question, correct_id in questions:

    # Normal search
    raw = search(question)

    # HyDE search
    answer = hyde(question)
    result = search(answer)

    if correct_id in raw:
        raw_hits += 1

    if correct_id in result:
        hyde_hits += 1

# Print results
print("\nTASK 4: HYDE RESULTS")

print("Raw Question Hit@3:", raw_hits / 10)
print("HyDE Hit@3:", hyde_hits / 10)

print("\nProduction usage:")
print("Raw Search - Simple questions")
print("Query Rewriting - Vague questions")
print("HyDE - Meaning-based questions")
