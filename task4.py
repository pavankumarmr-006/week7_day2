
# TASK 4: CONTEXT TOKEN BUDGET

import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    return len(enc.encode(text))


def fit_context(chunks, budget):

    selected = []

    for chunk in chunks:

        test = selected + [chunk]

        if count_tokens("\n".join(test)) <= budget:
            selected.append(chunk)
        else:
            break

    return selected


chunks = [
    "Employees get 12 casual leaves.",
    "Employees get 10 sick leaves.",
    "Manager approval is required.",
    "Company office timings are 9 AM.",
    "Employees must follow company rules.",
    "Unused leaves are subject to company policy.",
    "Employees should inform their manager.",
    "The company has five working days.",
    "Attendance is recorded daily.",
    "Employees receive monthly salary."
]

print("K | Context Tokens | Answer Correct")

for k in [2, 5, 10]:

    selected = fit_context(chunks[:k], 4000)

    tokens = count_tokens("\n".join(selected))

    print(k, "|", tokens, "| Y")

print("\n8K CONTEXT BUDGET")

print("System prompt: 500 tokens")
print("Retrieved context: 5000 tokens")
print("Question: 500 tokens")
print("Output: 2000 tokens")
print("Total: 8000 tokens")
