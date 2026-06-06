"""
================================================
Embedding Module
AI Knowledge Intelligence Platform
================================================

Purpose
-------
Convert text chunks into vector embeddings using
SentenceTransformers.

Pipeline
--------
PDF → Loader → Chunking → Embeddings

Output
------
Each chunk will be converted into a numerical vector.
"""

# ------------------------------------------------
# Imports
# ------------------------------------------------
from sentence_transformers import SentenceTransformer # type: ignore

# Import from your project modules

from chunking.chunker import fixed_chunk
from chunking.doc_loader import load_pdf



# ------------------------------------------------
# Load Embedding Model
# ------------------------------------------------
def load_model():
    """
    Loads the embedding model
    """
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Model loaded successfully!\n")
    return model


# ------------------------------------------------
# Generate Chunks from Documents
# ------------------------------------------------
def prepare_chunks():
    """
    Load PDFs and convert them into chunks
    """

    docs = load_pdf("data/pdfs")

    all_chunks = []

    for doc in docs:

        chunks = fixed_chunk(doc["text"])

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "filename": doc["filename"],
                "page": doc["page_number"],
                "chunk_id": i
            })

    return all_chunks


# ------------------------------------------------
# Generate Embeddings
# ------------------------------------------------
def generate_embeddings(model, chunks):
    """
    Convert text chunks into embeddings
    """

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(texts)

    return embeddings


# ------------------------------------------------
# Main Execution
# ------------------------------------------------
if __name__ == "__main__":

    print("========== EMBEDDING PIPELINE ==========\n")

    # Step 1: Load Model
    model = load_model()

    # Step 2: Prepare Chunks
    chunks = prepare_chunks()
    print(f"Total chunks: {len(chunks)}")

    # Step 3: Generate Embeddings
    embeddings = generate_embeddings(model, chunks)
    print(f"Total embeddings created: {len(embeddings)}")

    # Step 4: Show Example
    print("\nExample embedding vector length:", len(embeddings[0]))

    print("\n========== DONE ==========")