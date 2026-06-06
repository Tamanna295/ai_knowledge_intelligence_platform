import streamlit as st
import time

from retrieval.rag_pipeline import (
    prepare_data,
    build_index,
    retrieve,
    generate_answer
)

# ------------------------------------------
# PAGE CONFIG
# ------------------------------------------
st.set_page_config(page_title="AI Knowledge Platform", layout="wide")

# ------------------------------------------
# CUSTOM CSS (Premium UI)
# ------------------------------------------
st.markdown("""
<style>
/* Background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    border-radius: 15px;
    padding: 10px;
    margin: 5px 0;
    backdrop-filter: blur(10px);
    background: rgba(255,255,255,0.05);
}

/* Sidebar */
.css-1d391kg {
    background-color: #020617;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
    background: linear-gradient(90deg, #6366f1, #06b6d4);
    color: white;
}

/* Input box */
textarea, input {
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------
# SIDEBAR
# ------------------------------------------
st.sidebar.title("⚙️ Control Panel")

mode = st.sidebar.selectbox(
    "🧠 Answer Mode",
    ["Normal", "Strict", "Summary", "Structured"]
)

show_context = st.sidebar.checkbox("🔍 Show Retrieved Context")

# ------------------------------------------
# TITLE
# ------------------------------------------
st.title("🧠 AI Knowledge Intelligence Platform")
st.caption("🚀 Local RAG + LLM (Ollama)")

# ------------------------------------------
# LOAD SYSTEM
# ------------------------------------------
@st.cache_resource
def load_system():
    chunks = prepare_data()
    index, _ = build_index(chunks)
    return chunks, index

chunks, index = load_system()

# ------------------------------------------
# CHAT STATE
# ------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ------------------------------------------
# PROMPT MODIFIER
# ------------------------------------------
def modify_query(query, mode):
    if mode == "Strict":
        return query + " (Answer strictly from context only)"
    elif mode == "Summary":
        return "Summarize: " + query
    elif mode == "Structured":
        return query + " (Give answer in Definition, Explanation, Example format)"
    return query

# ------------------------------------------
# INPUT
# ------------------------------------------
query = st.chat_input("Ask your question...")

if query:
    start_time = time.time()

    modified_query = modify_query(query, mode)

    with st.spinner("🤖 Thinking..."):
        results = retrieve(modified_query, index, chunks)
        answer = generate_answer(modified_query, results)

    end_time = time.time()

    # Save history
    st.session_state.chat_history.append({
        "question": query,
        "answer": answer,
        "time": round(end_time - start_time, 2),
        "context": results
    })

# ------------------------------------------
# DISPLAY CHAT
# ------------------------------------------
for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):
        st.write(chat["answer"])

        st.caption(f"⏱ Response time: {chat['time']} sec")

        # Copy button
        st.code(chat["answer"], language="text")

        # Optional context
        if show_context:
            st.markdown("### 🔍 Retrieved Context")
            for chunk in chat["context"]:
                st.write(f"📄 {chunk['filename']} | Page {chunk['page']}")
                st.write(chunk["text"][:300] + "...")
                st.markdown("---")
                