
# TASK 2: INDEXING PIPELINE

import os
import time
import chromadb
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

db = chromadb.PersistentClient(path="./rag_db")
collection = db.get_or_create_collection("documents")

def index_documents(folder):

    start = time.time()
    total = 0

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        # LOAD AND PARSE
        if file.endswith(".pdf"):
            text = "\n".join(
                p.extract_text() or ""
                for p in PdfReader(path).pages
            )

        elif file.endswith(".docx"):
            text = "\n".join(
                p.text for p in Document(path).paragraphs
            )

        elif file.endswith(".txt"):
            text = open(path, encoding="utf-8").read()

        else:
            continue

        print("Loaded and parsed:", file)

        # CHUNK
        chunks = [text[i:i+500] for i in range(0, len(text), 500)]

        print("Chunks created:", len(chunks))

        # EMBED AND STORE
        for i, chunk in enumerate(chunks):

            vector = model.encode([chunk]).tolist()

            collection.upsert(
                ids=[file + "_" + str(i)],
                documents=[chunk],
                embeddings=vector,
                metadatas=[{
                    "source": file,
                    "page": 1,
                    "section": str(i)
                }]
            )

        total += len(chunks)

    print("Total chunks stored:", total)
    print("Time taken:", round(time.time()-start, 2), "seconds")


index_documents("documents")
