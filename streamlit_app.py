# app.py
"""
RAG Chatbot — Streamlit + OpenAI + Chroma (handbook-aware)
Features:
- Upload PDF (OCR fallback for scanned PDFs)
- Build local Chroma index with OpenAI embeddings
- Preset handbook queries & exam-style answers
- Retrieval -> OpenAI ChatCompletion with context + citations
- Confidence score (based on vector distance)
- Feedback widget (correct / incorrect)
- Quick contact buttons seeded from handbook
- Preloaded FAQ fallback
Notes: Do NOT commit your OpenAI key. Use environment variables in production.
"""

import os
from pathlib import Path

import chromadb
import openai
import streamlit as st
from chromadb.config import Settings

import rag
from rag import CHROMA_DIR_DEFAULT, DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL

# ---------------------------
# Config
# ---------------------------
st.set_page_config(page_title="AIU Handbook RAG Chatbot", layout="wide")

# ---------------------------
# Handbook presets & preloaded FAQ (seeded from uploaded handbook)
# ---------------------------
HANDBOOK_PRESETS = [
    {"label": "Graduation requirements", "query": "What are AIU graduation and clearance requirements?"},
    {"label": "Student Code of Conduct (summary)", "query": "Summarize AIU student code of conduct and typical penalties."},
    {"label": "Housing rules & clearance", "query": "What are AIU housing rules and the house clearance process?"},
    {"label": "Scholarships summary", "query": "What scholarships does AIU offer and key conditions?"},
    {"label": "Disciplinary penalties examples", "query": "Give examples of non-academic offences and penalties at AIU."},
    {"label": "International students — quick guide", "query": "What should international students know about health, visas and arrival?"}
]

PRELOADED_FAQ = [
    {
        "q": "What are the graduation requirements at AIU?",
        "a": "1) Meet academic requirements for your program. 2) Be cleared financially and by character. 3) Complete the university clearance form from the Registrar and Student Affairs. (AIU Student Handbook, July 2022)"
    },
    {
        "q": "What happens if I break the code of conduct?",
        "a": "Penalties range from warning letters and fines to suspension or expulsion depending on severity (e.g., harassment → suspension/expulsion). See the disciplinary schedule in the handbook. (AIU Student Handbook, July 2022)"
    },
    {
        "q": "How do I clear from university housing?",
        "a": "Sign the house clearance form and return keys; pay for damages and settle accounts. No certificate/transcript until housing clearance is complete. (AIU Student Handbook, July 2022)"
    },
    {
        "q": "What scholarships exist and conditions?",
        "a": "Types: merit, activities, hardship, staff scholarships and fellowships. All require good academic standing and (usually) good conduct; conditions vary. (AIU Student Handbook, July 2022)"
    },
]

QUICK_CONTACTS = {
    "Dean of Students": (
        "How do I contact the Dean of Students?",
        "You can contact the Dean of Students for disciplinary matters, welfare questions or clearance issues. Email: dean.students@aiu.ac.ke. See student affairs and clearance notes in the handbook. (AIU Student Handbook, July 2022)"
    ),
    "Registrar (Academics)": (
        "Contact for the Registrar?",
        "For academic records, transcripts, graduation processing and clearance, contact the Registrar's office. See graduation & clearance in the handbook. (AIU Student Handbook, July 2022)"
    ),
    "Housing Office": (
        "Housing contact?",
        "For room allocation, tenancy agreements and house clearance forms contact the Housing Officer. Housing rules and clearance are in the handbook. (AIU Student Handbook, July 2022)"
    ),
    "Finance Office": (
        "Finance Office contact?",
        "For fees, statements, and financial clearance, visit or email the Finance Office. Financial clearance is required for graduation and release of documents. (AIU Student Handbook, July 2022)"
    ),
}


# ---------------------------
# Helpers
# ---------------------------
def setting(name: str, default: str = "") -> str:
    """Read a setting from .streamlit/secrets.toml, then from the environment."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except FileNotFoundError:  # no secrets.toml
        pass
    return os.getenv(name, default)


@st.cache_resource(show_spinner=False)
def _chroma_client(path: str):
    # Chroma sends anonymous usage data unless told not to
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def resolve_persist_dir(value: str):
    """Absolute path of the index folder, or None when it is not inside the
    folder the app runs in. Every visitor can edit this field, so it must not
    reach the rest of the server's file system."""
    base = Path.cwd().resolve()
    path = (base / value.strip()).resolve()
    if base not in path.parents:
        return None
    return str(path)


def show_faq():
    st.markdown("### Frequently asked (no index needed)")
    for item in PRELOADED_FAQ:
        with st.expander(item["q"]):
            st.write(item["a"])


def ask(client, chroma, question: str, n_results: int, chat_model: str, embed_model: str, exam_mode: bool):
    """Answer a question from the index and keep it as the latest answer."""
    collection_name = st.session_state["collection_name"]
    if rag.get_collection_or_none(chroma, collection_name) is None:
        st.warning("The index is not in this Chroma persist directory. Build it again (left).")
        return
    try:
        with st.spinner("Querying LLM..."):
            docs = rag.retrieve_docs(chroma, client, collection_name, question, n_results=n_results, embed_model=embed_model)
            chat_history = st.session_state.get("chat_history", [])
            answer = rag.answer_with_context(client, chat_model, question, docs, chat_history, exam_mode)
    except openai.OpenAIError as err:
        st.error(f"OpenAI request failed: {err}")
        return
    st.session_state.setdefault("chat_history", []).append((question, answer))
    st.session_state["last_question"] = question
    st.session_state["last_answer"] = answer
    st.session_state["last_docs"] = docs


def record_feedback(verdict: str):
    st.session_state.setdefault("feedback", []).append({
        "question": st.session_state.get("last_question", ""),
        "answer": st.session_state.get("last_answer", ""),
        "feedback": verdict
    })


# ---------------------------
# Streamlit UI
# ---------------------------
def sidebar_inputs():
    st.sidebar.title("Settings & Keys")
    # A key from secrets or the environment is not put in the text box: the
    # browser would receive it, and the box's eye icon shows it to any visitor.
    openai_key = setting("OPENAI_API_KEY")
    if openai_key:
        st.sidebar.caption("Using the OpenAI API key from the app settings.")
    else:
        openai_key = st.sidebar.text_input("OpenAI API Key", type="password")
    chat_model = st.sidebar.selectbox("LLM model", options=[DEFAULT_CHAT_MODEL, "gpt-4o"], index=0)
    embed_model = st.sidebar.selectbox("Embeddings model", options=[DEFAULT_EMBED_MODEL, "text-embedding-3-large"], index=0)
    top_k = st.sidebar.slider("Retrieval top-k", min_value=1, max_value=8, value=3)
    chunk_size = st.sidebar.number_input("Chunk size (chars)", min_value=200, max_value=4000, value=1000, step=100)
    overlap = st.sidebar.number_input("Chunk overlap (chars)", min_value=0, max_value=1000, value=200, step=50)
    persist_dir = st.sidebar.text_input("Chroma persist directory", value=CHROMA_DIR_DEFAULT)
    exam_mode = st.sidebar.checkbox("Exam-style answers (short & simple)", value=True)
    st.sidebar.markdown("---")
    return openai_key, chat_model, embed_model, top_k, chunk_size, overlap, persist_dir, exam_mode


def main():
    st.title("🔐 AIU Handbook — RAG Chatbot (Streamlit + OpenAI)")
    st.markdown("Upload the AIU Student Handbook (July 2022), click **Build index**, then ask questions. Answers cite pages.")

    (openai_key, chat_model, embed_model, top_k, chunk_size, overlap, persist_dir, exam_mode) = sidebar_inputs()
    if not openai_key:
        st.error("OpenAI API key required. Set it in the sidebar or as env var OPENAI_API_KEY.")
        show_faq()
        st.stop()

    client = openai.OpenAI(api_key=openai_key)
    persist_path = resolve_persist_dir(persist_dir)
    if persist_path is None:
        st.error("The Chroma persist directory must be a folder inside the folder the app runs in.")
        st.stop()
    chroma = _chroma_client(persist_path)

    def answer(question: str, n_results: int):
        ask(client, chroma, question, n_results, chat_model, embed_model, exam_mode)

    col1, col2 = st.columns([2, 3])

    with col1:
        uploaded_file = st.file_uploader("Upload PDF (AIU Student Handbook recommended)", type=["pdf"])
        if uploaded_file:
            st.info(f"File: {uploaded_file.name} — size: {uploaded_file.size} bytes")
            build_btn = st.button("Build index for this PDF")
            if build_btn:
                with st.spinner("Extracting text and building vector store..."):
                    try:
                        result = rag.build_index(chroma, client, uploaded_file.getvalue(), embed_model=embed_model,
                                                 chunk_size=chunk_size, overlap=overlap)
                    except openai.OpenAIError as err:
                        result = {"error": f"OpenAI request failed: {err}"}
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.session_state["collection_name"] = result["collection_name"]
                    if result["reused"]:
                        st.success(f"Index already built for this PDF and these settings: {result['collection_name']}. Chunks: {result['chunks']}")
                    else:
                        st.success(f"Index built: {result['collection_name']}. Pages: {result['pages_count']}, Chunks: {result['chunks']}")
        else:
            st.info("No PDF uploaded yet — upload the AIU Student Handbook PDF to build a domain-aware index.")

        st.markdown("---")
        st.markdown("### Quick handbook queries")
        for preset in HANDBOOK_PRESETS:
            if st.button(preset["label"]):
                if "collection_name" not in st.session_state:
                    st.warning("Build an index for the handbook PDF first (above).")
                else:
                    answer(preset["query"], n_results=4)

        st.markdown("---")
        st.markdown("### Quick Contacts (Auto-Cited)")
        for label, (question, reply) in QUICK_CONTACTS.items():
            if st.button(label):
                st.session_state.setdefault("chat_history", []).append((question, reply))

        st.markdown("---")
        if st.button("Reset session (clear index & chat)"):
            st.session_state.clear()
            st.success("Session cleared. Re-upload PDF to rebuild index.")

    with col2:
        st.header("Chat")
        if "collection_name" not in st.session_state:
            st.info("Build an index first (left).")
            show_faq()
        else:
            question = st.text_input("Ask a question about the uploaded PDF", key="user_question")
            if st.button("Send") and question:
                answer(question, n_results=top_k)

        # The latest answer stays on screen, so its feedback buttons work
        if "last_answer" in st.session_state:
            st.markdown("### Answer")
            st.markdown(f"**Q:** {st.session_state['last_question']}")
            st.write(st.session_state["last_answer"])

            # Confidence (cosine similarity of the best match)
            docs = st.session_state.get("last_docs", [])
            score = rag.confidence(docs)
            if score is not None:
                st.info(f"Confidence score: {score:.2f} (1 = strong match)")
            else:
                st.info("Confidence score: N/A")

            # Sources
            st.markdown("**Sources / retrieved chunks (top results)**")
            for d in docs:
                md = d["metadata"]
                snippet = d["document"][:600].strip()
                page = md.get("page", "N/A")
                dist = d.get("distance", None)
                dist_text = f"{dist:.4f}" if isinstance(dist, (float, int)) else "N/A"
                st.markdown(f"- **[page {page}]** (dist: {dist_text}) — {snippet}...")
                st.caption("Source: AIU Student Handbook (July 2022)")

            # Feedback widget
            st.markdown("### Was this answer helpful?")
            colA, colB = st.columns(2)
            if colA.button("✔ Correct"):
                record_feedback("correct")
                st.success("Thanks! Feedback recorded.")
            if colB.button("❌ Incorrect"):
                record_feedback("incorrect")
                st.error("Feedback recorded.")

        st.markdown("---")
        st.markdown("### Chat history")
        chat_hist = st.session_state.get("chat_history", [])
        if chat_hist:
            for q, a in reversed(chat_hist[-20:]):
                st.markdown(f"**Q:** {q}")
                st.write(a)
                st.markdown("---")
        else:
            st.info("No chat history yet. Build an index and ask a question or use quick queries.")

    st.markdown("---")
    st.markdown("## Notes & tips")
    st.markdown("""
    - Keep chunk size ~800–1500 chars and overlap ~150–300 for good context coverage.
    - If PDF is scanned images (no text), the app will try OCR if OCR dependencies are installed.
    - Do NOT commit your OpenAI key to GitHub. Use environment variables on deployment platforms.
    - For large documents, create a separate collection per document (this app does).
    - Use exam-style prompts: 'Summarize in 3 bullet points' or 'Explain for grade-10 level'.
    """)

if __name__ == "__main__":
    main()
