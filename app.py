import os
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import streamlit as st
import chromadb
from groq import Groq
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer

# -------------------- Configuration --------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "rag_data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_DIR = DATA_DIR / "chroma_db"
BANNED_FILE = BASE_DIR / "banned_words.txt"

for folder in (DATA_DIR, UPLOAD_DIR, DB_DIR):
    folder.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "document_rag"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = "openai/gpt-oss-20b"  # Same model configured in your Colab notebook
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4
MAX_DISTANCE = 1.15

SYSTEM_PROMPT = """You are a document-grounded RAG assistant.
Answer ONLY using the supplied retrieved context. Do not use outside knowledge.
If the context does not contain the answer, say exactly:
"I don't know. I couldn't find this in the uploaded documents."
Keep the answer short and clear.
Cite the source file name and page or row number when available.
Never invent facts or citations.
"""

st.set_page_config(page_title="Document RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Document RAG Assistant")
st.caption("Upload PDF, DOCX, TXT, MD, or CSV documents, ingest them, and ask questions using only their content.")

# -------------------- Load shared resources --------------------
@st.cache_resource(show_spinner="Loading embedding model (first run can take a few minutes)...")
def load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL)

@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    return client, collection

embedder = load_embedder()
chroma_client, collection = load_collection()

# -------------------- Document loaders --------------------
def load_pdf(path: Path) -> List[Dict[str, str]]:
    records = []
    reader = PdfReader(str(path))
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({"text": text, "source": path.name, "location": f"page {page_no}"})
    return records

def load_docx(path: Path) -> List[Dict[str, str]]:
    records = []
    doc = Document(str(path))
    for para_no, para in enumerate(doc.paragraphs, start=1):
        if para.text.strip():
            records.append({"text": para.text, "source": path.name, "location": f"paragraph {para_no}"})
    for table_no, table in enumerate(doc.tables, start=1):
        for row_no, row in enumerate(table.rows, start=1):
            text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if text:
                records.append({"text": text, "source": path.name, "location": f"table {table_no}, row {row_no}"})
    return records

def load_text(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [{"text": text, "source": path.name, "location": "text file"}] if text.strip() else []

def load_csv(path: Path) -> List[Dict[str, str]]:
    df = pd.read_csv(path).fillna("")
    records = []
    for row_no, row in enumerate(df.to_dict(orient="records"), start=2):
        text = " | ".join(f"{key}: {value}" for key, value in row.items() if str(value).strip())
        if text:
            records.append({"text": text, "source": path.name, "location": f"row {row_no}"})
    return records

def load_file(path: Path) -> List[Dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix in (".txt", ".md"):
        return load_text(path)
    if suffix == ".csv":
        return load_csv(path)
    raise ValueError(f"Unsupported file type: {suffix}")

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = " ".join(str(text).split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def ingest_uploaded_files(uploaded_files):
    report = []
    for uploaded in uploaded_files or []:
        safe_name = Path(uploaded.name).name
        raw = uploaded.getvalue()
        digest = file_sha256(raw)
        file_id = "file_" + digest
        existing = collection.get(where={"file_id": file_id}, include=["metadatas"])
        if existing and existing.get("ids"):
            report.append({"File": safe_name, "Status": "Duplicate skipped", "Chunks": len(existing["ids"])})
            continue

        saved_path = UPLOAD_DIR / f"{digest}_{safe_name}"
        saved_path.write_bytes(raw)
        records = load_file(saved_path)
        documents, metadatas, ids = [], [], []
        for record_index, record in enumerate(records):
            for chunk_index, chunk in enumerate(chunk_text(record["text"])):
                documents.append(chunk)
                metadatas.append({
                    "source": safe_name,
                    "location": record["location"],
                    "file_id": file_id,
                    "chunk_no": chunk_index
                })
                ids.append(f"{digest}_{record_index}_{chunk_index}")

        if not documents:
            report.append({"File": safe_name, "Status": "No readable text", "Chunks": 0})
            continue

        vectors = embedder.encode(documents, normalize_embeddings=True).tolist()
        collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=vectors)
        report.append({"File": safe_name, "Status": "Ingested", "Chunks": len(documents)})
    return pd.DataFrame(report, columns=["File", "Status", "Chunks"])

def knowledge_base_table():
    data = collection.get(include=["metadatas"])
    counts = {}
    for meta in data.get("metadatas", []) or []:
        name = meta.get("source", "unknown")
        counts[name] = counts.get(name, 0) + 1
    return pd.DataFrame(
        [{"File name": name, "Chunks": count} for name, count in sorted(counts.items())],
        columns=["File name", "Chunks"]
    )

def get_banned_words():
    if not BANNED_FILE.exists():
        BANNED_FILE.write_text(
            "# Add one banned word or phrase per line.\n",
            encoding="utf-8"
        )
    return [
        line.strip().lower()
        for line in BANNED_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

def contains_banned(text: str, banned_words: List[str]) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in banned_words)

def retrieve(question: str):
    if collection.count() == 0:
        return []
    query_vector = embedder.encode([question], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=query_vector,
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    found = []
    for document, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        if float(distance) <= MAX_DISTANCE:
            found.append({"text": document, "metadata": metadata, "distance": float(distance)})
    return found

def generate_answer(question: str, retrieved_chunks, api_key: str) -> str:
    context = "\n\n---\n\n".join(
        f"SOURCE: {item['metadata'].get('source')} ({item['metadata'].get('location')})\n"
        f"CONTENT: {item['text']}"
        for item in retrieved_chunks
    )
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"RETRIEVED CONTEXT:\n{context}\n\nQUESTION:\n{question}"}
        ],
        temperature=0.1,
        max_tokens=500
    )
    return completion.choices[0].message.content.strip()

# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=st.secrets.get("GROQ_API_KEY", "") if "GROQ_API_KEY" in st.secrets else "",
        placeholder="gsk_...",
        help="You can also add GROQ_API_KEY in Streamlit Secrets."
    )
    st.caption(f"Groq model: `{MODEL_NAME}`")
    st.divider()
    st.markdown("**Supported files:** PDF, DOCX, TXT, MD, CSV")
    st.markdown("**Banned words:** configured in `banned_words.txt`")

# -------------------- Main layout --------------------
left, right = st.columns([1, 1.5], gap="large")

with left:
    st.subheader("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Select one or more documents",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True
    )
    if st.button("📥 Ingest documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one document first.")
        else:
            try:
                with st.spinner("Loading, chunking, embedding, and storing documents..."):
                    report = ingest_uploaded_files(uploaded_files)
                st.success("Document ingestion finished.")
                st.dataframe(report, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Ingestion error: {exc}")

    st.subheader("2. Knowledge base")
    st.dataframe(knowledge_base_table(), use_container_width=True, hide_index=True)
    st.caption(f"Total stored chunks: {collection.count()}")

with right:
    st.subheader("3. Chat with your documents")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question from your uploaded documents...")
    if question:
        banned = get_banned_words()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if contains_banned(question, banned):
                answer = "Sorry, I can't help with that request because it contains a restricted word."
                st.warning(answer)
                st.session_state["last_retrieved"] = []
            elif not api_key.strip():
                answer = "Please add your Groq API key in the sidebar before asking questions."
                st.error(answer)
                st.session_state["last_retrieved"] = []
            else:
                retrieved = retrieve(question)
                st.session_state["last_retrieved"] = retrieved
                if not retrieved:
                    answer = "I don't know. I couldn't find the answer in the uploaded documents."
                    st.markdown(answer)
                else:
                    try:
                        with st.spinner("Generating answer with Groq..."):
                            answer = generate_answer(question, retrieved, api_key.strip())
                        if contains_banned(answer, banned):
                            answer = "Sorry, I can't provide that answer because it contains a restricted word."
                        st.markdown(answer)
                    except Exception as exc:
                        answer = f"Groq/API error: {exc}"
                        st.error(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.expander("🔎 Retrieved chunks from the latest question", expanded=False):
        chunks = st.session_state.get("last_retrieved", [])
        if not chunks:
            st.write("No retrieved chunks to display yet.")
        else:
            for i, item in enumerate(chunks, start=1):
                meta = item["metadata"]
                st.markdown(
                    f"**{i}. {meta.get('source')} — {meta.get('location')}** "
                    f"(distance: {item['distance']:.3f})"
                )
                st.write(item["text"])
                st.divider()
