# services/policy_rag.py
from __future__ import annotations
import os
import pickle
from pathlib import Path
import numpy as np
import faiss
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Ollama (local LLM) client setup
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:7b")

# Ollama ignores key
client = OpenAI(base_url=OLLAMA_URL, api_key="not-needed")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = PROJECT_ROOT / "policies" / "treasury_policy.md"
CACHE_FILE = PROJECT_ROOT / "vector_cache.pkl"

# Models (embedding + generation both from Ollama)
EMBEDDING_MODEL = OLLAMA_MODEL
GENERATION_MODEL = OLLAMA_MODEL

# Prompt template (to prevent <think> leakage)
PROMPT_TEMPLATE = """
You are a helpful treasury compliance assistant.

Instructions:
- Only use the policy snippets below to answer.
- Do not include hidden reasoning, <think> tags, or system-style notes.
- Respond in plain English, concise and professional.
- Always cite snippets by number when referencing them.

Policy Snippets:
{context}

User Question:
{query}

Answer:
"""


def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks."""
    chunks: list[str] = []
    if not text:
        return chunks
    step = chunk_size - overlap
    i = 0
    while i < len(text):
        chunks.append(text[i: i + chunk_size])
        i += step
    return chunks


def _embed_with_ollama(chunks: list[str], model: str = EMBEDDING_MODEL) -> np.ndarray:
    """Call Ollama embeddings endpoint (via OpenAI SDK)."""
    vectors = []
    for ch in chunks:
        resp = client.embeddings.create(model=model, input=ch)
        vectors.append(resp.data[0].embedding)
    return np.array(vectors, dtype="float32")


def build_index_in_memory(chunk_size: int = 2000, overlap: int = 200):
    """Read policy, chunk, embed (Ollama), build & return faiss Index + chunks list.
       Uses cached embeddings if available.
    """
    if not POLICY_FILE.exists():
        raise FileNotFoundError(f"Policy file not found at {POLICY_FILE}")

    if CACHE_FILE.exists():
        with open(CACHE_FILE, "rb") as f:
            index, chunks = pickle.load(f)
        return index, chunks

    text = POLICY_FILE.read_text(encoding="utf8")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise RuntimeError("No chunks created from policy file")

    vecs = _embed_with_ollama(chunks, model=EMBEDDING_MODEL)

    faiss.normalize_L2(vecs)
    d = vecs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(vecs)

    with open(CACHE_FILE, "wb") as f:
        pickle.dump((index, chunks), f)

    return index, chunks


def retrieve(query: str, k: int = 3) -> list[str]:
    """Return top-k policy chunks similar to query."""
    index, chunks = build_index_in_memory()
    qvec = _embed_with_ollama([query], model=EMBEDDING_MODEL)
    faiss.normalize_L2(qvec)
    scores, idxs = index.search(qvec, k)
    ids = idxs[0].tolist()
    return [chunks[i] for i in ids if 0 <= i < len(chunks)]


def explain_plan(query: str = "Explain treasury compliance", top_k: int = 4) -> str:
    """Retrieve policy chunks and ask Ollama LLM to generate explanation."""
    snippets = retrieve(query, k=top_k)
    context_text = "\n\n".join(
        f"Snippet {i+1}:\n{sn}" for i, sn in enumerate(snippets)
    )

    prompt = PROMPT_TEMPLATE.format(context=context_text, query=query)

    try:
        resp = client.chat.completions.create(
            model=GENERATION_MODEL,
            messages=[
                {"role": "system", "content": "You are a treasury compliance assistant."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Ollama generation failed: {e}\n\nPolicy context:\n\n{context_text}"
