from pathlib import Path
import zipfile, textwrap, os

base = Path("/mnt/data/DocuMind-AI")
base.mkdir(exist_ok=True)

app_code = r'''import os
import hashlib
from io import BytesIO

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PyPDF2 import PdfReader


# =========================================================
# 1. APP CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
else:
    client = None


# =========================================================
# 2. CUSTOM UI / THEME
# =========================================================
st.markdown(
    """
    <style>
    :root {
        --bg: #0b1020;
        --panel: #131c31;
        --panel-2: #1a2740;
        --border: #2b3a58;
        --text: #f4f7ff;
        --muted: #b7c3d8;
        --purple: #9b7bff;
        --cyan: #43d9e8;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(111, 76, 255, .14), transparent 30%),
            radial-gradient(circle at 90% 8%, rgba(67, 217, 232, .09), transparent 25%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: rgba(11, 16, 32, .92); }
    [data-testid="stSidebar"] {
        background: #10182b;
        border-right: 1px solid var(--border);
    }

    /* Main text: force readable contrast across Streamlit widgets */
    html, body, [class*="css"], p, label, li, span, div {
        color: var(--text);
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: var(--muted);
    }
    h1, h2, h3, h4 {
        color: #ffffff !important;
        letter-spacing: -.025em;
    }

    /* Inputs */
    .stTextInput input, .stTextArea textarea,
    [data-testid="stChatInput"] textarea {
        background: #17243b !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #405274 !important;
        border-radius: 12px !important;
    }
    .stTextInput input::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #aab8ce !important;
        -webkit-text-fill-color: #aab8ce !important;
    }
    [data-testid="stFileUploader"] section {
        background: #17243b;
        border: 1px dashed #536789;
        border-radius: 14px;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span {
        color: #e5edff !important;
    }

    /* Chat: explicit background and text colors fix hard-to-read messages */
    [data-testid="stChatMessage"] {
        background: #15223a !important;
        border: 1px solid #30415f !important;
        border-radius: 16px !important;
        padding: 14px 16px !important;
        margin-bottom: 12px !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] .stMarkdown {
        color: #f4f7ff !important;
        -webkit-text-fill-color: #f4f7ff !important;
        line-height: 1.65;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #202b45 !important;
    }
    [data-testid="stChatInput"] {
        background: #111b30 !important;
        border: 1px solid #405274 !important;
        border-radius: 16px !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(110deg, #7655e8, #4b8de8);
        color: #ffffff !important;
        border: 0;
        border-radius: 11px;
        font-weight: 650;
        min-height: 42px;
    }
    .stButton > button:hover {
        border: 1px solid #b8a7ff;
        filter: brightness(1.08);
    }

    /* Cards and labels */
    .hero {
        background: linear-gradient(120deg, rgba(117, 83, 232, .22), rgba(67, 217, 232, .10));
        border: 1px solid #39476b;
        border-radius: 22px;
        padding: 28px 30px;
        margin-bottom: 20px;
    }
    .hero-kicker {
        color: #9debf2 !important;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero-title {
        color: #ffffff !important;
        font-size: clamp(30px, 4vw, 44px);
        font-weight: 850;
        margin: 8px 0;
    }
    .hero-copy {
        color: #d3def2 !important;
        font-size: 16px;
        max-width: 760px;
    }
    .metric-card {
        background: #141f35;
        border: 1px solid #2e3d5c;
        border-radius: 15px;
        padding: 15px 17px;
    }
    .metric-label { color: #aebbd1 !important; font-size: 12px; }
    .metric-value { color: #ffffff !important; font-size: 25px; font-weight: 800; }
    .small-note { color: #aebbd1 !important; font-size: 12px; }
    a { color: #65dce8 !important; text-decoration: none; }
    a:hover { text-decoration: underline; }
    hr { border-color: #2b3a58 !important; }
    [data-testid="stExpander"] {
        background: #131e33;
        border: 1px solid #2b3a58;
        border-radius: 12px;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. SESSION STATE
# =========================================================
DEFAULTS = {
    "chunks": [],
    "faiss_index": None,
    "chat_history": [],
    "processed_files": [],
    "file_fingerprints": [],
    "document_count": 0,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 4. PDF EXTRACTION + TEXT CHUNKING
# =========================================================
def extract_pdf_pages(uploaded_file):
    """Return extracted text page-by-page from one uploaded PDF."""
    reader = PdfReader(BytesIO(uploaded_file.getvalue()))

    if reader.is_encrypted:
        try:
            result = reader.decrypt("")
            if result == 0:
                raise ValueError("This PDF is password-protected.")
        except Exception as exc:
            raise ValueError("Could not open this password-protected PDF.") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text:
            pages.append({
                "text": text,
                "source": uploaded_file.name,
                "page": page_number,
            })
    return pages


def split_into_chunks(pages, chunk_size=1100, overlap=160):
    """Split each page into overlapping chunks and preserve source metadata."""
    output = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()
            if piece:
                output.append({
                    "text": piece,
                    "source": page["source"],
                    "page": page["page"],
                })
            if end >= len(text):
                break
            start = end - overlap
    return output


# =========================================================
# 5. GEMINI EMBEDDINGS + FAISS SEARCH
# =========================================================
def embed_texts(texts, task_type):
    """Create Gemini embeddings in small batches."""
    vectors = []
    batch_size = 24

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=768,
            ),
        )
        for item in response.embeddings:
            vectors.append(item.values)

    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix


def build_search_index(chunks):
    texts = [item["text"] for item in chunks]
    vectors = embed_texts(texts, "RETRIEVAL_DOCUMENT")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve_relevant_chunks(question, top_k=5):
    query_vector = embed_texts([question], "RETRIEVAL_QUERY")
    scores, indices = st.session_state.faiss_index.search(query_vector, top_k)

    matches = []
    for score, index_id in zip(scores[0], indices[0]):
        if index_id < 0:
            continue
        item = dict(st.session_state.chunks[int(index_id)])
        item["score"] = float(score)
        matches.append(item)
    return matches


# =========================================================
# 6. ANSWER GENERATION
# =========================================================
def generate_answer(question, retrieved_chunks):
    context_parts = []
    for number, item in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Source {number}: {item['source']}, page {item['page']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are DocuMind AI, a careful assistant that answers questions using
the user's uploaded PDF documents.

Rules:
1. Answer using the CONTEXT below. Do not invent facts.
2. If the answer is not present in the context, clearly say that you
   could not find it in the uploaded documents.
3. Explain in simple, clear language.
4. Use headings or bullet points when they improve readability.
5. When useful, mention the source PDF name and page number.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=1200,
        ),
    )
    return response.text or "I couldn't generate an answer. Please try again."


# =========================================================
# 7. DOCUMENT PROCESSING
# =========================================================
def process_documents(uploaded_files):
    if not uploaded_files:
        st.warning("Please upload at least one PDF first.")
        return

    all_pages = []
    successful_files = []
    errors = []

    progress = st.progress(0, text="Reading your PDF files...")
    for position, uploaded_file in enumerate(uploaded_files, start=1):
        try:
            pages = extract_pdf_pages(uploaded_file)
            if not pages:
                errors.append(f"{uploaded_file.name}: No selectable text found.")
            else:
                all_pages.extend(pages)
                successful_files.append(uploaded_file.name)
        except Exception as exc:
            errors.append(f"{uploaded_file.name}: {exc}")
        progress.progress(
            position / (len(uploaded_files) + 1),
            text=f"Reading {uploaded_file.name}...",
        )

    chunks = split_into_chunks(all_pages)
    if not chunks:
        progress.empty()
        st.error(
            "No readable text was found. If your PDFs are scanned images, "
            "you will need OCR support."
        )
        for error in errors:
            st.warning(error)
        return

    try:
        progress.progress(0.85, text="Creating searchable document index...")
        index = build_search_index(chunks)

        # Replace the previous index only after the new index is built successfully.
        st.session_state.chunks = chunks
        st.session_state.faiss_index = index
        st.session_state.processed_files = successful_files
        st.session_state.file_fingerprints = [
            hashlib.sha256(f.getvalue()).hexdigest() for f in uploaded_files
        ]
        st.session_state.document_count = len(successful_files)
        st.session_state.chat_history = []

        progress.progress(1.0, text="Your documents are ready!")
        st.success(
            f"Successfully indexed {len(successful_files)} PDF(s) "
            f"and created {len(chunks)} searchable text chunks."
        )
    except Exception as exc:
        st.error(f"Could not create the document index: {exc}")
    finally:
        progress.empty()

    for error in errors:
        st.warning(error)


# =========================================================
# 8. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 📚 DocuMind AI")
    st.caption("Your personal PDF research assistant")
    st.divider()

    st.markdown("### Upload documents")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload text-based PDFs. Scanned PDFs need OCR.",
    )

    if st.button("⚡ Process PDFs", use_container_width=True):
        process_documents(uploaded_files)

    st.divider()
    st.markdown("### Workspace")
    if st.session_state.faiss_index is not None:
        st.success("Documents indexed and ready")
        st.write(f"**PDF files:** {st.session_state.document_count}")
        st.write(f"**Text chunks:** {len(st.session_state.chunks)}")
        with st.expander("View uploaded files"):
            for filename in st.session_state.processed_files:
                st.write(f"📄 {filename}")
    else:
        st.info("Upload PDFs and click Process PDFs to begin.")

    if st.button("🗑️ Clear workspace", use_container_width=True):
        for key, value in DEFAULTS.items():
            st.session_state[key] = value
        st.rerun()

    st.divider()
    st.markdown("### Developer")
    st.markdown(
        '[<span>🌐 Portfolio</span>](https://myfirstsportfolio.netlify.app/)',
        unsafe_allow_html=True,
    )
    st.markdown(
        '[<span>💻 GitHub</span>](https://github.com/vinne01)',
        unsafe_allow_html=True,
    )
    st.caption("Built with Python • Streamlit • Gemini • FAISS")


# =========================================================
# 9. MAIN HEADER + METRICS
# =========================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI-powered document workspace</div>
        <div class="hero-title">DocuMind AI</div>
        <div class="hero-copy">
            Chat with multiple PDF documents, find relevant information,
            and get clear answers grounded in your uploaded files.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

metric1, metric2, metric3 = st.columns(3)
with metric1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">PDF DOCUMENTS</div>'
        f'<div class="metric-value">{st.session_state.document_count}</div></div>',
        unsafe_allow_html=True,
    )
with metric2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">SEARCHABLE CHUNKS</div>'
        f'<div class="metric-value">{len(st.session_state.chunks)}</div></div>',
        unsafe_allow_html=True,
    )
with metric3:
    status = "Ready" if st.session_state.faiss_index is not None else "Waiting"
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">WORKSPACE STATUS</div>'
        f'<div class="metric-value">{status}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")


# =========================================================
# 10. CHAT INTERFACE
# =========================================================
st.markdown("### 💬 Ask your documents")
st.caption(
    "Ask a question about any uploaded PDF. DocuMind AI will search "
    "the documents and show the sources used."
)

if not GEMINI_API_KEY:
    st.error(
        "Gemini API key is missing. Add GEMINI_API_KEY=your_key to your "
        ".env file, then restart Streamlit."
    )
elif st.session_state.faiss_index is None:
    st.info(
        "👈 Start by uploading one or more PDF files in the sidebar, "
        "then click **Process PDFs**."
    )

# Render previous conversation
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 Sources used"):
                for source in message["sources"]:
                    st.markdown(
                        f"- **{source['source']}** — Page {source['page']}"
                    )

question = st.chat_input(
    "Ask something about your PDFs...",
    disabled=(not GEMINI_API_KEY or st.session_state.faiss_index is None),
)

if question:
    st.session_state.chat_history.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your PDFs and preparing an answer..."):
            try:
                relevant_chunks = retrieve_relevant_chunks(question)
                answer = generate_answer(question, relevant_chunks)
                st.markdown(answer)

                if relevant_chunks:
                    with st.expander("📚 Sources used"):
                        for source in relevant_chunks:
                            st.markdown(
                                f"- **{source['source']}** — Page {source['page']}"
                            )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": relevant_chunks,
                })
            except Exception as exc:
                error_message = (
                    "Something went wrong while answering. Check your API key, "
                    "model names, internet connection, and Gemini API quota. "
                    f"\n\nTechnical details: `{exc}`"
                )
                st.error(error_message)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                })


# =========================================================
# 11. FOOTER
# =========================================================
st.divider()
st.markdown(
    """
    <div style="text-align:center; padding: 8px 0 18px 0;">
        <div style="color:#aebbd1; font-size:12px;">
            DocuMind AI · Multi-PDF Conversational RAG Assistant
        </div>
        <div style="font-size:12px; margin-top:6px;">
            <a href="https://myfirstsportfolio.netlify.app/" target="_blank">Portfolio</a>
            &nbsp; · &nbsp;
            <a href="https://github.com/vinne01" target="_blank">GitHub</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
'''
requirements = """streamlit
google-genai
PyPDF2
numpy
faiss-cpu
python-dotenv
"""
env_example = """GEMINI_API_KEY=PASTE_YOUR_NEW_GEMINI_API_KEY_HERE
GEMINI_CHAT_MODEL=gemini-3.8-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
"""
gitignore = """.env
venv/
env/
__pycache__/
*.pyc
.streamlit/secrets.toml
.vscode/
.DS_Store
Thumbs.db
*.log
"""
readme = """# DocuMind AI

A Streamlit-based multi-PDF RAG assistant using Google Gemini embeddings, FAISS vector search, and Gemini chat generation.

## Features
- Upload multiple PDF files
- Extract and chunk PDF text with source/page metadata
- Semantic retrieval with Gemini embeddings + FAISS
- Ask questions and receive context-grounded answers
- Source file and page references
- Dark navy / purple / cyan interface with high-contrast chat text
- Portfolio and GitHub links in the sidebar and footer

## Setup (Windows PowerShell)

```powershell
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your own Gemini API key. Never commit `.env` to GitHub.

Run:

```powershell
streamlit run app.py
```

## Notes
- This starter project works best with text-based PDFs. Scanned PDFs need OCR.
- The FAISS index and chat history are held in Streamlit session state and are not permanently saved.
- Check the current Google AI model availability for your API key if a model-not-found error occurs.
"""
(base/"app.py").write_text(app_code, encoding="utf-8")
(base/"requirements.txt").write_text(requirements, encoding="utf-8")
(base/".env.example").write_text(env_example, encoding="utf-8")
(base/".gitignore").write_text(gitignore, encoding="utf-8")
(base/"README.md").write_text(readme, encoding="utf-8")

zip_path = Path("/mnt/data/DocuMind-AI-starter.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in base.iterdir():
        z.write(p, arcname=f"DocuMind-AI/{p.name}")

print(f"Created {zip_path}")
