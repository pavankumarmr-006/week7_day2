
# TASK 1: WHY RAG

context = """
Employees get 12 casual leaves per year.
Employees get 10 sick leaves per year.
Manager approval is needed for more than 3 consecutive days.
"""

questions = [
    "How many casual leaves?",
    "How many sick leaves?",
    "Who approves leave?",
    "How many consecutive days need approval?",
    "Can unused leaves be carried forward?"
]

before = [
    "15 days",
    "10 days",
    "HR manager",
    "5 days",
    "Yes"
]

after = [
    "12 days",
    "10 days",
    "Manager",
    "More than 3 days",
    "Not mentioned"
]

print("BEFORE ADDING CONTEXT")

for q, a in zip(questions, before):
    print("\nQuestion:", q)
    print("Answer:", a)

print("\nAFTER ADDING CONTEXT")

for q, a in zip(questions, after):
    print("\nQuestion:", q)
    print("Answer:", a)

print("\nWHY RAG?")
print("1. Uses updated documents.")
print("2. Reduces hallucinations.")
print("3. No retraining required.")
print("4. Saves time and money.")
print("5. Provides accurate information.")
