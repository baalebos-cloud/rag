import os
import tempfile

import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval import HybridIndex, fastembed_embedder

# ---------- Setup ----------
load_dotenv()


def get_secret(name: str):
    # Locally this comes from .env; on Streamlit Cloud it comes from
    # the Secrets manager, which may not always populate os.environ.
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:
        return None


GATEWAY_URL = get_secret("GATEWAY_URL")
GATEWAY_API_KEY = get_secret("GATEWAY_API_KEY")

st.set_page_config(page_title="Talk to my documents", page_icon="📄")
st.title("📄 Talk to my documents")
st.caption("Upload a PDF, then ask questions grounded in its content.")

if not GATEWAY_URL or not GATEWAY_API_KEY:
    st.error("Missing GATEWAY_URL or GATEWAY_API_KEY. Check your .env file.")
    st.stop()


def ask_gateway(prompt: str) -> str:
    """Send a prompt to the n8n gateway and return the generated text."""
    response = requests.post(
        GATEWAY_URL,
        headers={
            "Content-Type": "application/json",
            "x-api-key": GATEWAY_API_KEY,
        },
        json={"message": prompt, "mode": "auto"},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("output"):
        raise RuntimeError(f"Gateway returned no output: {data}")
    return data["output"]


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def get_embedder():
    """Load the embedding model once per server. Returns None if it can't load."""
    try:
        return fastembed_embedder()
    except Exception as e:  # e.g. no network to download the model
        st.warning(f"Semantic search unavailable, using keyword search only: {e}")
        return None


# ---------- Session state ----------
for key, default in {"chunks": None, "index": None, "file_id": None, "messages": []}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Sidebar: retrieval settings ----------
with st.sidebar:
    st.header("Retrieval")
    method = st.radio(
        "Search method",
        options=["hybrid", "dense", "tfidf"],
        format_func={
            "hybrid": "Hybrid (keyword + semantic)",
            "dense": "Semantic (embeddings)",
            "tfidf": "Keyword (TF-IDF)",
        }.get,
    )
    top_k = st.slider("Chunks to retrieve", 2, 8, 4)

# ---------- Step 1: Upload + process document ----------
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

# Re-index whenever a different file is uploaded (not just the first one).
if uploaded_file is not None and uploaded_file.file_id != st.session_state.file_id:
    with st.spinner("Reading and indexing your document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        try:
            pages = PyPDFLoader(tmp_path).load()
        finally:
            os.remove(tmp_path)

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]

        if not chunks:
            st.error("No text found in this PDF. Is it a scanned image?")
            st.stop()

        st.session_state.chunks = chunks
        st.session_state.index = HybridIndex(
            [c.page_content for c in chunks], embedder=get_embedder()
        )
        st.session_state.file_id = uploaded_file.file_id
        st.session_state.messages = []

    mode = "keyword + semantic" if st.session_state.index.has_dense else "keyword only"
    st.success(f"Indexed {len(chunks)} chunks ({mode}). Ask away!")


def retrieve_relevant_chunks(question: str, k: int, method: str):
    hits = st.session_state.index.search(question, k=k, method=method)
    return [(st.session_state.chunks[i], score) for i, score in hits]


# ---------- Step 2: Chat interface ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your document...")

if question:
    if st.session_state.chunks is None:
        st.warning("Please upload a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                relevant = retrieve_relevant_chunks(question, top_k, method)

                context = "\n\n---\n\n".join(doc.page_content for doc, _ in relevant)

                prompt = (
                    "Answer the question using ONLY the context below. "
                    "If the answer isn't in the context, say you don't know.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                )

                try:
                    answer = ask_gateway(prompt)
                except Exception as e:
                    answer = f"Something went wrong calling the gateway: {e}"

                st.markdown(answer)

                with st.expander(f"Show source excerpts used ({method})"):
                    for i, (doc, score) in enumerate(relevant, start=1):
                        page = doc.metadata.get("page", "?")
                        st.markdown(f"**Excerpt {i} (page {page}, score {score:.3f}):**")
                        st.text(doc.page_content[:400] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})
