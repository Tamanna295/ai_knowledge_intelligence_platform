"""
========================================================
Chunking Engine
AI Knowledge Intelligence Platform
========================================================

Purpose:
--------
This module converts long documents into smaller chunks
that can later be embedded and stored in a vector database.

Why Chunking?
-------------
Large Language Models cannot process very large documents
efficiently. Therefore we split documents into smaller
overlapping chunks.

Example Pipeline
----------------
PDF → Loader → Chunking → Embeddings → Vector DB

Chunking Strategy Implemented Here
----------------------------------
1. Fixed Chunking
2. Overlap to preserve context

Example
-------
Original Text:
    "Computer networks allow devices to communicate..."

Chunked Output:
    Chunk 1 → "Computer networks allow devices..."
    Chunk 2 → "...devices communicate using protocols..."

========================================================
"""

# Import the PDF loader we built earlier
from chunking.doc_loader import load_pdf


# -----------------------------------------------------
# Fixed Chunking Function
# -----------------------------------------------------
def fixed_chunk(text, chunk_size=500, overlap=50):
    """
    Splits text into fixed-size chunks.

    Parameters
    ----------
    text : str
        The original document text.

    chunk_size : int
        Maximum number of characters in each chunk.

    overlap : int
        Number of characters shared between chunks
        to preserve context.

    Returns
    -------
    list
        List of text chunks.
    """

    chunks = []

    # Starting position
    start = 0

    # Continue until entire text is processed
    while start < len(text):

        # Define end of chunk
        end = start + chunk_size

        # Extract chunk
        chunk = text[start:end]

        # Store chunk
        chunks.append(chunk)

        # Move start forward while keeping overlap
        start = end - overlap

    return chunks


# -----------------------------------------------------
# Main Execution
# -----------------------------------------------------
if __name__ == "__main__":

    """
    Step 1
    ------
    Load documents from the PDF loader
    """

    docs = load_pdf("data/pdfs")

    """
    Step 2
    ------
    Apply chunking to each document page
    """

    all_chunks = []

    for doc in docs:

        # Create chunks from the page text
        chunks = fixed_chunk(doc["text"])

        # Store chunk with metadata
        for chunk in chunks:

            all_chunks.append({
                "text": chunk,
                "filename": doc["filename"],
                "page": doc["page_number"]
            })

    """
    Step 3
    ------
    Show chunk statistics
    """

    print("===================================")
    print("Chunking Completed")
    print("Total chunks created:", len(all_chunks))
    print("===================================")

    """
    Step 4
    ------
    Display sample chunks
    """

    for chunk in all_chunks[:3]:

        print("\n--- Chunk Preview ---")
        print("Source:", chunk["filename"])
        print("Page:", chunk["page"])
        print("Text:", chunk["text"][:200])