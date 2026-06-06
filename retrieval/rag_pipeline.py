"""
===========================================
RAG Pipeline (Local LLM - Ollama)
===========================================

Flow:
Query → Embedding → FAISS → Retrieval → Local LLM → Answer
"""

# ------------------------------------------
# Imports
# ------------------------------------------
from sentence_transformers import SentenceTransformer  # type: ignore
import faiss  # type: ignore
import numpy as np  # type: ignore

from prompts.prompt_loader import load_prompt

from chunking.chunker import fixed_chunk
from chunking.doc_loader import load_pdf

import ollama # type: ignore


# ------------------------------------------
# Load Embedding Model
# ------------------------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# ------------------------------------------
# Prepare Data
# ------------------------------------------
def prepare_data():
    docs = load_pdf("data/pdfs")

    chunks = []

    for doc in docs:
        chunked = fixed_chunk(doc["text"])

        for chunk in chunked:
            chunks.append({
                "text": chunk,
                "filename": doc["filename"],
                "page": doc["page_number"]
            })

    return chunks


# ------------------------------------------
# Build FAISS Index
# ------------------------------------------
def build_index(chunks):
    texts = [c["text"] for c in chunks]

    embeddings = embedding_model.encode(texts)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index, embeddings


# ------------------------------------------
# Retrieve Relevant Chunks
# ------------------------------------------
def retrieve(query, index, chunks, top_k=3):
    query_vec = embedding_model.encode([query]).astype("float32")

    distances, indices = index.search(query_vec, top_k)

    results = [chunks[i] for i in indices[0]]

    return results


# ------------------------------------------
# Generate Answer using Local LLM
# ------------------------------------------
def generate_answer(query, retrieved_chunks):

    context = "\n\n".join([chunk["text"] for chunk in retrieved_chunks])

    # Load prompt template
    template = load_prompt("qa_prompt")

    # Inject values
    prompt = template.format(
        context=context,
        query=query
    )

    response = ollama.chat(
        model="llama3",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


# ------------------------------------------
# Main Execution
# ------------------------------------------
if __name__ == "__main__":

    print("========== LOCAL RAG PIPELINE ==========\n")

    # Step 1: Load data
    chunks = prepare_data()
    print(f"Total chunks: {len(chunks)}")

    # Step 2: Build index
    index, _ = build_index(chunks)
    print("FAISS index ready!")

    # Step 3: Query
    query = input("\nEnter your question: ")

    # Step 4: Retrieve
    results = retrieve(query, index, chunks)

    # Step 5: Generate answer
    answer = generate_answer(query, results)

    print("\n========== ANSWER ==========\n")
    print(answer)