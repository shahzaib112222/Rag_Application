import os
import gdown
import faiss
import gradio as gr
import numpy as np

from groq import Groq
from sentence_transformers import SentenceTransformer

# =========================
# CONFIG
# =========================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if GROQ_API_KEY is None:
    raise ValueError("❌ GROQ_API_KEY environment variable not set")

client = Groq(api_key=GROQ_API_KEY)

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"

# Google Drive Knowledge Base
FILE_ID = "1mvfM1pGfvkyilwJ2pn3dHiVA-v0Kbotc"
LOCAL_FILE = "knowledge_base.txt"

# =========================
# LOAD MODELS
# =========================
embedder = SentenceTransformer(EMBED_MODEL)

faiss_index = None
documents = []

# =========================
# HELPERS
# =========================
def download_kb():
    url = f"https://drive.google.com/uc?id={FILE_ID}"
    gdown.download(url, LOCAL_FILE, quiet=True)


def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


def load_knowledge_base():
    global faiss_index, documents

    download_kb()

    with open(LOCAL_FILE, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    chunks = chunk_text(text)
    documents = chunks

    embeddings = embedder.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embeddings)

    return f"✅ Knowledge Base Loaded | Chunks: {len(chunks)}"


def ask_question(query):
    if faiss_index is None:
        return "<div class='answer-box'>❌ Knowledge base not loaded.</div>"

    query_embedding = embedder.encode([query]).astype("float32")
    distances, indices = faiss_index.search(query_embedding, k=4)

    if distances[0][0] > 1.2:
        return "<div class='answer-box'>❌ <b>I don’t know.</b><br>This question is outside my knowledge base.</div>"

    context = "\n\n".join(documents[i] for i in indices[0])

    prompt = f"""
You are a strict knowledge-based assistant.

Rules:
- Answer ONLY using the provided context.
- If the answer is not present, say: "I don't know".
- Do NOT guess.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    return f"""
    <div class='answer-box'>
        <h3>✅ Answer</h3>
        {response.choices[0].message.content}
    </div>
    """

# =========================
# LOAD KB AT START
# =========================
status_message = load_knowledge_base()

# =========================
# GRADIO UI (HF SAFE)
# =========================
CUSTOM_CSS = """
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

.container {
    max-width: 900px;
    margin: auto;
}

.answer-box {
    border: 2px solid #22d3ee;
    border-radius: 16px;
    padding: 20px;
    background-color: #020617;
    color: #e5e7eb;
    font-size: 16px;
}

.title {
    text-align: center;
    font-size: 32px;
    font-weight: bold;
    color: #22d3ee;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 20px;
}
"""

with gr.Blocks(css=CUSTOM_CSS) as demo:

    with gr.Column(elem_classes="container"):

        gr.HTML("""
        <div class="title">🧠 Knowledge Base RAG App</div>
        <div class="subtitle">
            Ask questions strictly from the pre-loaded knowledge base
        </div>
        """)

        gr.HTML(f"""
        <p style="color:#22c55e; text-align:center;">
            {status_message}
        </p>
        """)

        question = gr.Textbox(
            label="🔍 Ask a Question",
            placeholder="Example: Which buildings are located in New York?",
            lines=2
        )

        ask_btn = gr.Button("🚀 Get Answer")

        answer = gr.HTML(
            value="<div class='answer-box'>Answer will appear here...</div>"
        )

        ask_btn.click(
            ask_question,
            inputs=question,
            outputs=answer
        )

demo.launch()
