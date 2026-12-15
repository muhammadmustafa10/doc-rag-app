"""
DocChat – a PDF Question-Answering app (RAG)
--------------------------------------------
Pipeline:
  PDF -> text extraction (pypdf) -> tokenization + chunking (tiktoken)
      -> embeddings (fastembed, open-source BGE model) -> FAISS vector index
      -> retrieve top-k chunks -> Groq LLM (open-source models) -> answer

Run locally:   streamlit run app.py
"""

import hashlib
import io
import os

import faiss
import numpy as np
import streamlit as st
from groq import Groq
import groq
from pypdf import PdfReader
from fastembed import TextEmbedding

# ----------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="DocChat · Ask your PDF",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # open-source, small, fast, CPU friendly
DEFAULT_LLM = "openai/gpt-oss-120b"           # open-weight model hosted on Groq (change in sidebar)

# ----------------------------------------------------------------------------
# Styling: vibrant gradient theme, animations, responsive layout
# ----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&display=swap');

:root {
  --violet: #7c3aed;
  --pink: #ec4899;
  --cyan: #06b6d4;
  --amber: #f59e0b;
  --ink: #0b1020;
  --panel: rgba(255, 255, 255, 0.06);
  --panel-border: rgba(255, 255, 255, 0.14);
  --text: #eef2ff;
  --muted: #a5b0d6;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {
  font-family: 'Sora', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}

/* Animated mesh background */
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(124, 58, 237, 0.35), transparent 60%),
    radial-gradient(900px 500px at 100% 10%, rgba(6, 182, 212, 0.25), transparent 60%),
    radial-gradient(900px 600px at 50% 110%, rgba(236, 72, 153, 0.25), transparent 60%),
    var(--ink);
  background-attachment: fixed;
  color: var(--text);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 1100px; }

/* ---------- Hero ---------- */
.hero {
  position: relative;
  padding: 2.2rem 2rem;
  border-radius: 24px;
  background: linear-gradient(120deg, rgba(124,58,237,.35), rgba(236,72,153,.28), rgba(6,182,212,.30));
  background-size: 220% 220%;
  animation: gradientShift 10s ease infinite, heroIn .8s cubic-bezier(.2,.8,.2,1) both;
  border: 1px solid var(--panel-border);
  overflow: hidden;
  margin-bottom: 1.5rem;
}
.hero::after {
  content: "";
  position: absolute; inset: -40% -10% auto auto;
  width: 320px; height: 320px; border-radius: 50%;
  background: radial-gradient(circle, rgba(255,255,255,.25), transparent 65%);
  animation: floaty 7s ease-in-out infinite;
  pointer-events: none;
}
.hero h1 {
  font-size: clamp(1.8rem, 4.5vw, 3rem);
  font-weight: 800; letter-spacing: -0.02em; margin: 0 0 .4rem 0;
  background: linear-gradient(90deg, #fff, #ffd1f0, #a5f3fc, #fff);
  background-size: 250% auto;
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: shine 6s linear infinite;
}
.hero p { color: #e0e7ff; font-size: clamp(.95rem, 2.2vw, 1.1rem); margin: 0; max-width: 60ch; }

/* ---------- Stat cards ---------- */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .9rem; margin: 1rem 0 1.4rem; }
.stat {
  background: var(--panel);
  border: 1px solid var(--panel-border);
  border-radius: 18px; padding: 1rem 1.1rem;
  backdrop-filter: blur(10px);
  transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
.stat:hover { transform: translateY(-4px); border-color: rgba(255,255,255,.35); box-shadow: 0 14px 30px rgba(124,58,237,.25); }
.stat .num { font-size: 1.7rem; font-weight: 800; background: linear-gradient(90deg, var(--cyan), var(--pink)); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.stat .lbl { color: var(--muted); font-size: .82rem; }

/* ---------- Steps (empty state) ---------- */
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-top: 1rem; }
.step {
  background: var(--panel); border: 1px solid var(--panel-border);
  border-radius: 18px; padding: 1.2rem; backdrop-filter: blur(10px);
  transition: transform .25s ease, box-shadow .25s ease;
}
.step:hover { transform: translateY(-5px); box-shadow: 0 16px 34px rgba(236,72,153,.22); }
.step .ico { font-size: 1.8rem; display: inline-block; animation: floaty 4s ease-in-out infinite; }
.step h4 { margin: .5rem 0 .25rem 0; font-size: 1rem; color: #fff; }
.step p { margin: 0; color: var(--muted); font-size: .87rem; line-height: 1.5; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(20,16,50,.96), rgba(11,16,32,.98));
  border-right: 1px solid var(--panel-border);
}
section[data-testid="stSidebar"] * { color: var(--text); }
.side-title { font-weight: 800; font-size: 1.25rem; margin-bottom: .2rem; }
.badge {
  display: inline-block; padding: .25rem .7rem; border-radius: 999px;
  font-size: .76rem; font-weight: 600; margin: .2rem 0 .6rem 0;
}
.badge.ok  { background: rgba(16,185,129,.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,.5); }
.badge.own { background: rgba(6,182,212,.18);  color: #67e8f9; border: 1px solid rgba(6,182,212,.5); }
.badge.bad { background: rgba(244,63,94,.18);  color: #fda4af; border: 1px solid rgba(244,63,94,.5); animation: pulse 1.8s infinite; }

/* ---------- Inputs & buttons ---------- */
.stButton > button, .stDownloadButton > button {
  background: linear-gradient(90deg, var(--violet), var(--pink));
  color: #fff; border: 0; border-radius: 12px; font-weight: 600;
  padding: .55rem 1.1rem;
  transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(236,72,153,.4); filter: brightness(1.08); }
.stButton > button:active { transform: translateY(0); }

[data-testid="stFileUploader"] section {
  background: var(--panel); border: 2px dashed rgba(167,139,250,.7);
  border-radius: 18px; transition: border-color .25s ease, background .25s ease;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--pink); background: rgba(236,72,153,.08); }

.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
  background: rgba(255,255,255,.07) !important; color: var(--text) !important;
  border-radius: 10px !important; border: 1px solid var(--panel-border) !important;
}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
  background: var(--panel); border: 1px solid var(--panel-border);
  border-radius: 18px; padding: 1rem 1.1rem; margin-bottom: .8rem;
  backdrop-filter: blur(10px);
  animation: msgIn .45s cubic-bezier(.2,.8,.2,1) both;
}
[data-testid="stChatInput"] { border-radius: 16px; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; }
[data-testid="stBottom"] > div { background: transparent !important; }

.source-chip {
  display: inline-block; margin: .15rem .3rem .15rem 0; padding: .15rem .6rem;
  border-radius: 999px; font-size: .75rem; font-weight: 600;
  background: rgba(124,58,237,.25); border: 1px solid rgba(167,139,250,.5); color: #ddd6fe;
}

[data-testid="stExpander"] { border: 1px solid var(--panel-border); border-radius: 14px; background: var(--panel); }
[data-testid="stExpander"] * { color: var(--text); }

/* ---------- Keyframes ---------- */
@keyframes gradientShift { 0% {background-position: 0% 50%} 50% {background-position: 100% 50%} 100% {background-position: 0% 50%} }
@keyframes shine { to { background-position: 250% center; } }
@keyframes heroIn { from { opacity: 0; transform: translateY(18px) scale(.985); } to { opacity: 1; transform: none; } }
@keyframes msgIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes floaty { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-12px); } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(244,63,94,.5);} 50% { box-shadow: 0 0 0 8px rgba(244,63,94,0);} }

/* ---------- Responsive ---------- */
@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
  .hero { padding: 1.4rem 1.1rem; border-radius: 18px; }
  .stats { grid-template-columns: repeat(2, 1fr); }
  .stat .num { font-size: 1.35rem; }
  .steps { grid-template-columns: 1fr; }
}

@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Helpers: API key, tokenizer, embeddings
# ----------------------------------------------------------------------------
def get_default_api_key() -> str:
    """Developer's key: from Streamlit secrets (cloud) or environment (local)."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


@st.cache_resource(show_spinner=False)
def load_tokenizer():
    """Load a tokenizer for token-based chunking. Falls back to word splitting."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return {
            "name": "tiktoken (cl100k_base)",
            "encode": enc.encode,
            "decode": enc.decode,
        }
    except Exception:
        return {
            "name": "word-level fallback",
            "encode": lambda t: t.split(),
            "decode": lambda toks: " ".join(toks),
        }


@st.cache_resource(show_spinner=False)
def load_embedder():
    """Load the open-source embedding model once per server process."""
    return TextEmbedding(model_name=EMBED_MODEL_NAME)


# ----------------------------------------------------------------------------
# RAG pipeline
# ----------------------------------------------------------------------------
def extract_pages(file_bytes: bytes):
    """Return a list of (page_number, text) for every page that has text."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return len(reader.pages), pages


def chunk_pages(pages, chunk_size: int, overlap: int):
    """
    Tokenize the whole document, then slide a window of `chunk_size` tokens
    with `overlap` tokens of shared context. Each chunk remembers its page range.
    """
    tok = load_tokenizer()
    all_tokens, token_pages = [], []
    for page_no, text in pages:
        toks = tok["encode"](text)
        all_tokens.extend(toks)
        token_pages.extend([page_no] * len(toks))

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(all_tokens), step):
        window = all_tokens[start : start + chunk_size]
        if not window:
            break
        text = tok["decode"](window).strip()
        if len(text) < 20:
            continue
        p_start = token_pages[start]
        p_end = token_pages[min(start + len(window), len(token_pages)) - 1]
        chunks.append({"text": text, "page_start": p_start, "page_end": p_end})
        if start + chunk_size >= len(all_tokens):
            break
    return chunks, len(all_tokens)


def embed_chunks(chunks, progress_cb=None):
    """Create normalized embeddings for all chunks (in batches)."""
    embedder = load_embedder()
    texts = [c["text"] for c in chunks]
    vectors, batch = [], 64
    for i in range(0, len(texts), batch):
        part = list(embedder.embed(texts[i : i + batch]))
        vectors.extend(part)
        if progress_cb:
            progress_cb(min(1.0, (i + batch) / len(texts)))
    arr = np.array(vectors, dtype="float32")
    faiss.normalize_L2(arr)
    return arr


def build_faiss_index(vectors: np.ndarray):
    """Inner product on normalized vectors == cosine similarity."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(query: str, k: int):
    embedder = load_embedder()
    q = np.array(list(embedder.query_embed([query])), dtype="float32")
    faiss.normalize_L2(q)
    k = min(k, st.session_state.index.ntotal)
    scores, ids = st.session_state.index.search(q, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        item = dict(st.session_state.chunks[idx])
        item["score"] = float(score)
        results.append(item)
    return results


SYSTEM_PROMPT = (
    "You are DocChat, a precise assistant that answers questions about a PDF document. "
    "Use ONLY the provided context excerpts to answer. If the answer is not in the "
    "context, say you could not find it in the document – do not make things up. "
    "Be clear and concise, use bullet points when helpful, and mention page numbers "
    "like (p. 4) when you rely on a specific excerpt."
)


def build_messages(question: str, contexts, history, max_history: int = 6):
    context_block = "\n\n".join(
        f"[Excerpt {i + 1} | pages {c['page_start']}-{c['page_end']}]\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-max_history:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append(
        {
            "role": "user",
            "content": f"Context from the document:\n{context_block}\n\nQuestion: {question}",
        }
    )
    return messages


def stream_answer(client: Groq, model: str, messages, temperature: float):
    """Yield text pieces from the Groq streaming API."""
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=2048,  # reasoning models spend part of this budget on thinking
        stream=True,
    )
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"  # faster answers, fewer tokens used
    stream = client.chat.completions.create(**kwargs)
    for event in stream:
        delta = event.choices[0].delta.content
        if delta:
            yield delta


def friendly_error(err: Exception) -> str:
    detail = getattr(err, "message", None) or str(err)
    if isinstance(err, groq.AuthenticationError):
        return (
            "🔑 **The API key was rejected.** Paste a valid Groq API key in the sidebar "
            "(get one free at console.groq.com/keys)."
        )
    if isinstance(err, (groq.NotFoundError, groq.BadRequestError, groq.PermissionDeniedError)):
        return (
            "🤖 **Groq did not accept this model/request.** Click **Browse available models** "
            "in the sidebar and pick one from the list. Groq's reply: "
            f"`{detail}`"
        )
    if isinstance(err, groq.RateLimitError):
        return "⏳ **Rate limit reached.** Wait a moment, or use your own API key in the sidebar."
    if isinstance(err, groq.APIConnectionError):
        return "🌐 **Could not reach Groq.** Check your internet connection and try again."
    return f"⚠️ **Something went wrong:** {detail}"


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
for key, default in {
    "index": None,
    "chunks": [],
    "doc_name": None,
    "doc_hash": None,
    "stats": {},
    "messages": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ----------------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">⚙️ Settings</div>', unsafe_allow_html=True)

    st.markdown("**🔑 Groq API key**")
    user_key = st.text_input(
        "Your Groq API key",
        type="password",
        placeholder="gsk_... (optional)",
        help="Leave empty to use the app's built-in key. If it stops working, paste your own key here.",
        label_visibility="collapsed",
    )
    default_key = get_default_api_key()
    active_key = user_key.strip() or default_key

    if user_key.strip():
        st.markdown('<span class="badge own">Using your key</span>', unsafe_allow_html=True)
    elif default_key:
        st.markdown('<span class="badge ok">Using built-in key</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge bad">No API key set</span>', unsafe_allow_html=True)

    if st.button("Test connection", use_container_width=True):
        if not active_key:
            st.error("Add an API key first.")
        else:
            try:
                Groq(api_key=active_key).models.list()
                st.success("Connected to Groq ✔")
            except Exception as e:
                st.error(friendly_error(e))

    st.markdown("**🤖 Model name**")
    st.session_state.setdefault("model_input", DEFAULT_LLM)
    st.text_input(
        "Model",
        key="model_input",
        help="Any chat model ID available on Groq, e.g. openai/gpt-oss-120b. "
        "Click 'Browse available models' to see what your key can use.",
        label_visibility="collapsed",
    )
    model_name = st.session_state.model_input.strip() or DEFAULT_LLM

    def _pick_model():
        st.session_state.model_input = st.session_state.model_pick

    if st.button("Browse available models", use_container_width=True):
        if not active_key:
            st.error("Add an API key first.")
        else:
            try:
                ids = sorted(m.id for m in Groq(api_key=active_key).models.list().data)
                skip = ("whisper", "orpheus", "guard", "tts", "embed")
                st.session_state.model_list = [i for i in ids if not any(x in i for x in skip)]
            except Exception as e:
                st.error(friendly_error(e))

    if st.session_state.get("model_list"):
        st.selectbox(
            "Pick a model",
            st.session_state.model_list,
            index=None,
            placeholder="Choose a model…",
            key="model_pick",
            on_change=_pick_model,
        )

    st.divider()
    st.markdown("**🧪 Retrieval options**")
    chunk_size = st.slider("Chunk size (tokens)", 150, 1000, 400, 50)
    overlap = st.slider("Chunk overlap (tokens)", 0, 300, 60, 10)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    st.caption("Changing chunk size or overlap applies the next time you upload a PDF.")

    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if c2.button("🗑️ Reset", use_container_width=True):
        for k in ["index", "doc_name", "doc_hash"]:
            st.session_state[k] = None
        st.session_state.chunks, st.session_state.messages, st.session_state.stats = [], [], {}
        st.rerun()

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>DocChat — ask your PDF anything</h1>
  <p>Upload a document and get answers grounded in its own pages. Powered by open-source
  embeddings, a FAISS vector index, and open-source LLMs running on Groq.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Upload + indexing
# ----------------------------------------------------------------------------
uploaded = st.file_uploader("Drop a PDF here", type=["pdf"], label_visibility="collapsed")

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    if file_hash != st.session_state.doc_hash:
        with st.status("Reading your document…", expanded=True) as status:
            try:
                st.write("📄 Extracting text from PDF")
                total_pages, pages = extract_pages(file_bytes)
                if not pages:
                    status.update(label="No text found", state="error")
                    st.error(
                        "This PDF has no selectable text (it may be a scanned image). "
                        "Please upload a text-based PDF or run OCR on it first."
                    )
                    st.stop()

                st.write("✂️ Tokenizing and splitting into chunks")
                chunks, total_tokens = chunk_pages(pages, chunk_size, min(overlap, chunk_size - 1))

                st.write(f"🧠 Creating embeddings for {len(chunks)} chunks")
                bar = st.progress(0.0)
                vectors = embed_chunks(chunks, progress_cb=bar.progress)

                st.write("🗂️ Storing vectors in FAISS")
                index = build_faiss_index(vectors)

                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.doc_name = uploaded.name
                st.session_state.doc_hash = file_hash
                st.session_state.messages = []
                st.session_state.stats = {
                    "pages": total_pages,
                    "chunks": len(chunks),
                    "tokens": total_tokens,
                    "dim": vectors.shape[1],
                }
                status.update(label="Document ready ✔", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Could not process the PDF", state="error")
                st.error(f"⚠️ {e}")
                st.stop()

# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
if st.session_state.index is None:
    st.markdown(
        """
<div class="steps">
  <div class="step"><div class="ico">📤</div><h4>Upload a PDF</h4>
    <p>Reports, papers, contracts, manuals – any PDF with selectable text.</p></div>
  <div class="step"><div class="ico">🧬</div><h4>We index it</h4>
    <p>Text is tokenized, chunked, embedded and stored in a FAISS vector database.</p></div>
  <div class="step"><div class="ico">💬</div><h4>Ask questions</h4>
    <p>The most relevant passages are sent to the model, and answers cite their pages.</p></div>
  <div class="step"><div class="ico">🔐</div><h4>Bring your own key</h4>
    <p>If the built-in key stops working, add yours in the sidebar.</p></div>
</div>
""",
        unsafe_allow_html=True,
    )
else:
    s = st.session_state.stats
    st.markdown(
        f"""
<div class="stats">
  <div class="stat"><div class="num">{s['pages']}</div><div class="lbl">Pages</div></div>
  <div class="stat"><div class="num">{s['chunks']}</div><div class="lbl">Chunks indexed</div></div>
  <div class="stat"><div class="num">{s['tokens']:,}</div><div class="lbl">Tokens</div></div>
  <div class="stat"><div class="num">{s['dim']}</div><div class="lbl">Vector dimensions</div></div>
</div>
<span class="source-chip">📎 {st.session_state.doc_name}</span>
<span class="source-chip">Tokenizer: {load_tokenizer()['name']}</span>
<span class="source-chip">Embeddings: {EMBED_MODEL_NAME}</span>
""",
        unsafe_allow_html=True,
    )
    st.write("")

    # Replay chat history
    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "✨"):
            st.markdown(m["content"])
            if m.get("sources"):
                chips = "".join(
                    f'<span class="source-chip">p. {c["page_start"]}'
                    f'{"–" + str(c["page_end"]) if c["page_end"] != c["page_start"] else ""}'
                    f' · {c["score"]:.2f}</span>'
                    for c in m["sources"]
                )
                st.markdown(chips, unsafe_allow_html=True)

    question = st.chat_input("Ask a question about your document…")

    if question:
        if not active_key:
            st.error("Add a Groq API key in the sidebar to start chatting.")
            st.stop()

        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="✨"):
            try:
                with st.spinner("Searching the document…"):
                    contexts = retrieve(question, top_k)

                messages = build_messages(question, contexts, st.session_state.messages)
                client = Groq(api_key=active_key)
                answer = st.write_stream(stream_answer(client, model_name, messages, temperature))

                chips = "".join(
                    f'<span class="source-chip">p. {c["page_start"]}'
                    f'{"–" + str(c["page_end"]) if c["page_end"] != c["page_start"] else ""}'
                    f' · {c["score"]:.2f}</span>'
                    for c in contexts
                )
                st.markdown(chips, unsafe_allow_html=True)
                with st.expander("View retrieved passages"):
                    for i, c in enumerate(contexts, 1):
                        st.markdown(
                            f"**Excerpt {i}** · pages {c['page_start']}–{c['page_end']} · "
                            f"similarity {c['score']:.2f}"
                        )
                        st.caption(c["text"])

                st.session_state.messages.append({"role": "user", "content": question})
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": contexts}
                )
            except Exception as e:
                st.error(friendly_error(e))
