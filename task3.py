
# TASK 3: QUERY PIPELINE USING GEMINI

import os
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai

# Connect Gemini
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect ChromaDB
db = chromadb.PersistentClient(path="./rag_db")
collection = db.get_collection("documents")


def answer(question, k=4):

    # 1. Embed question
    vector = model.encode([question]).tolist()

    # 2. Retrieve chunks
    result = collection.query(
        query_embeddings=vector,
        n_results=k
    )

    chunks = result["documents"][0]
    scores = result["distances"][0]

    print("\nRetrieved chunks:", chunks)

    # 3. Fallback
    if not chunks or scores[0] > 1.0:
        return "I don't have information on that"

    # 4. Build prompt
    context = "\n".join(chunks)

    prompt = f"""
    Answer ONLY using the context below.

    Context: {context}

    Question: {question}
    """

    # 5. Call Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    return response.text


# Test questions
questions = [
    "How many casual leaves?",
    "How many sick leaves?",
    "What are office timings?",
    "How many days work from home?",
    "When is salary paid?",
    "How long is probation?",
    "Who won the World Cup?",
    "What is the capital of Japan?",
    "What is the price of a car?",
    "Who is the president of America?"
]

for q in questions:
    print("\nQuestion:", q)
    print("Answer:", answer(q))
