"""
===========================================
FAISS Vector Store
AI Knowledge Intelligence Platform
===========================================

Purpose:
--------
Store embeddings and perform similarity search.
"""

import faiss# type: ignore
import numpy as np  # type: ignore

from sentence_transformers import SentenceTransformer  # type: ignore
from chunking.chunker import fixed_chunk
from chunking.doc_loader import load_pdf


# -------------------------------------------
# Load Model
# -------------------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------------------------
# Prepare Data
# -------------------------------------------
def prepare_data():
    docs = load_pdf("data/pdfs")

    chunks = []

    for doc in docs:
        chunked_text = fixed_chunk(doc["text"])

        for chunk in chunked_text:
            chunks.append({
                "text": chunk,
                "filename": doc["filename"],
                "page": doc["page_number"]
            })

    return chunks


# -------------------------------------------
# Create FAISS Index
# -------------------------------------------
def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


# -------------------------------------------
# Search Function
# -------------------------------------------
def search(query, model, index, chunks, top_k=3):

    query_vector = model.encode([query])

    distances, indices = index.search(query_vector, top_k)

    results = []

    for i in indices[0]:
        results.append(chunks[i])

    return results


# -------------------------------------------
# Main Execution
# -------------------------------------------
if __name__ == "__main__":

    print("========== FAISS PIPELINE ==========\n")

    # Step 1: Prepare Data
    chunks = prepare_data()
    print(f"Total chunks: {len(chunks)}")

    # Step 2: Generate Embeddings
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts)

    embeddings = np.array(embeddings).astype("float32")

    print("Embeddings created!")

    # Step 3: Create FAISS Index
    index = create_faiss_index(embeddings)
    print("FAISS index created!\n")

    # Step 4: Test Search
    query = "What is a computer network?"

    results = search(query, model, index, chunks)

    print("Query:", query)
    print("\nTop Results:\n")

    for res in results:
        print("Source:", res["filename"])
        print("Page:", res["page"])
        print("Text:", res["text"][:200])
        print("-" * 50)