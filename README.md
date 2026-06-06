#  AI Knowledge Intelligence Platform

Welcome to the **AI Knowledge Intelligence Platform**! This is a complete, enterprise-grade **Retrieval-Augmented Generation (RAG)** system designed to let you chat intelligently with your own documents (like PDFs, datasets, and research papers) completely offline.

Whether you are a seasoned AI engineer or a beginner just starting your coding journey, this project is built to be easy to understand, easy to run, and visually stunning.

---

##  What is this project? (For Beginners)

Imagine you have a 1,000-page PDF document. Reading it to find one specific answer takes hours. 
Standard AI models (like ChatGPT) don't know what's inside *your* specific document because it wasn't trained on it.

**This project solves that using RAG.**
1. **R (Retrieval)**: It searches through your documents to find the exact paragraphs relevant to your question.
2. **A (Augmented)**: It attaches those paragraphs to your question as "Context".
3. **G (Generation)**: It sends the context and the question to an AI, which reads it and gives you a perfect, accurate answer without guessing or "hallucinating".

---

##  Key Features

* ** Multi-Document Ingestion**: Upload PDFs, CSVs, and Text files.
* ** Smart Text Chunking**: Splits massive documents into perfectly sized, overlapping readable pieces.
* ** Local AI Processing**: Uses **SentenceTransformers** for understanding text and **Ollama (LLaMA 3)** for generating answers. 100% offline, zero API costs, and completely private.
* ** Blazing Fast Search**: Uses **FAISS** (Facebook AI Similarity Search) to instantly find the right document snippet among thousands.
* ** 3D Glassmorphism UI**: A gorgeous, newly designed custom web interface built with **Streamlit** and pure CSS. It features futuristic glowing elements, chat memory, and multiple "AI Prompt Modes".

---

##  Tech Stack

**Programming Language:** Python 

* ** LLM & Orchestration:** Ollama, LangChain, LlamaIndex
* ** Vector Search:** FAISS & ChromaDB
* ** Embedding Model:** `all-MiniLM-L6-v2` (SentenceTransformers)
* ** Metadata Database:** MySQL, PostgreSQL, SQLAlchemy
* ** Beautiful Frontend:** Streamlit + Custom Dark UI CSS

---

##  Getting Started (Step-by-Step)

Here is how you can get this project running on your computer.

### 1. Prerequisites
* **Python 3.8+** installed on your system.
* **Ollama** installed on your machine (Download from ollama.com) to run the AI model locally.
* **VS Code** (or your favorite code editor).

### 2. Setup the Environment
Open your terminal (inside VS Code) and navigate to this folder. First, create a virtual environment to keep your Python packages safe and isolated:

```bash
# Create the environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# Activate it (Mac/Linux)
source venv/bin/activate
```

### 3. Install Dependencies
Run the following command to download all the necessary AI libraries:
```bash
pip install -r requirements.txt
```

### 4. Pull the Local AI Model
You need to tell Ollama to download the LLaMA model that powers the brain of this project:
```bash
ollama run llama3
```

### 5. Launch the Beautiful UI
Navigate into the `ui` folder and start the Streamlit frontend!
```bash
cd ui
streamlit run app.py
```
A browser tab will automatically open displaying the futuristic 3D chat interface!

---

##  Folder Structure Explained

```text
ai_knowledge_intelligence_platform/
│
├── data/             # Put your raw PDFs and CSVs here!
├── chunking/         # Scripts that chop your documents into smaller pieces.
├── embeddings/       # Converts your text pieces into number vectors (AI language).
├── database/         # SQL configurations to save metadata about your files.
├── retrieval/        # The FAISS logic that quickly searches for matches.
├── prompts/          # Instructions we give to the AI to format its answers.
├── ui/               # The gorgeous Streamlit chat layout and custom CSS styling.
│   ├── app.py        # Main user interface file.
│   ├── style.css     # The magic that makes the UI look 3D and glass-like.
│   └── UI_Explanation.md # Learner guide explaining the UI code!
│
├── requirements.txt  # List of all Python packages needed to run the project.
└── README.md         # The file you are reading right now!
```

---

##  Core Components Deep Dive (How it all works)

If you are learning to code, here is exactly what is happening under the hood:

### 1. Chunking Engine 
When you feed a huge document to an AI, it gets confused. The chunking engine splits paragraphs into chunks of ~500 characters, with a 50-character "overlap". Overlapping ensures we don't accidentally cut a sentence in half!

### 2. Embeddings 
Computers don't understand English; they understand numbers. We use a model called `all-MiniLM-L6-v2` to read a chunk of text and turn it into an array of 384 numbers (called an **Embedding**). If two sentences have similar meanings, their number arrays will be mathematically close to each other.

### 3. Vector Database (FAISS)
FAISS acts as our highly optimized filing cabinet. Instead of doing "Control+F" for exact words, we give FAISS the math array (embedding) of our question. It instantly calculates distances and returns the 3 most relevant document chunks.

### 4. Generation (Ollama) 
Once FAISS finds the relevant context, we combine it with the user's question into a "Prompt" (found in the `prompts/` folder) and send it to LLaMA 3. The AI reads the context and constructs a human-like, accurate reply.

### 5. Streamlit Frontend 
We use `app.py` in the `ui` folder to tie everything together. We've overridden Streamlit's default basic theme with `style.css` to build an enterprise-level, modern "Glassmorphism" interface—complete with state tracking (so it remembers your conversation history) and dynamic AI prompt selectors.

---
*Built with for the AI community. Happy coding!*
