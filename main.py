#!/usr/bin/env python
# FASTAPI EASY-RAG application

import os
import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from openai import OpenAI

from collections_manager import CollectionsManager

load_dotenv()

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

# Initialize OpenAI-compatible client (used to call qwen3:1.7b)
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


import requests

def try_get_nomic_embedder():
    def ollama_embed(texts: List[str]):
        model = os.getenv("EMBED_MODEL", "nomic-embed-text")
        embeddings = []
        for text in texts:
            response = requests.post(
                "http://localhost:11434/api/embeddings",
                json={"model": model, "prompt": text}
            )
            res_json = response.json()
            if "embedding" in res_json:
                embeddings.append(res_json["embedding"])
            else:
                raise Exception(f"Ollama error: {res_json}")
        return embeddings
    return ollama_embed


embedder = try_get_nomic_embedder()
cm = CollectionsManager(embedder=embedder)

app = FastAPI(title="EASY-RAG")


import docx
import io

def convert_to_markdown(filename: str, data: bytes) -> str:
    # استفاده از حافظه برای خواندن فایل بدون نیاز به ذخیره سازی روی دیسک
    doc = docx.Document(io.BytesIO(data))
    full_text = [para.text for para in doc.paragraphs]
    return "\n".join(full_text)


def chunk_text(text: str, strategy: str = "chars", size: int = 1000) -> List[str]:
    if strategy == "chars":
        chunks = [text[i:i+size] for i in range(0, len(text), size)]
        return chunks
    # default: split on paragraphs roughly
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    out = []
    cur = ""
    for p in paragraphs:
        if len(cur) + len(p) + 2 <= size:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


@app.post("/ingest")
async def ingest(
    collection: str = Form(...),
    files: List[UploadFile] = File(...),
    chunk_strategy: str = Form("chars"),
    chunk_size: int = Form(1000),
):
    """Ingest uploaded files: convert to markdown, store files, chunk, embed and save to collection."""
    cm.create_collection(collection)
    provenance = []
    total_added = 0
    for up in files:
        data = await up.read()
        original_path = STATIC_DIR / up.filename
        with open(original_path, "wb") as f:
            f.write(data)

        md_text = convert_to_markdown(up.filename, data)
        md_name = up.filename + ".md"
        md_path = STATIC_DIR / md_name
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)

        chunks = chunk_text(md_text, strategy=chunk_strategy, size=chunk_size)
        ids = [f"{up.filename}::chunk::{i}" for i in range(len(chunks))]
        metadatas = []
        for i, chunk in enumerate(chunks):
            metadatas.append({
                "source_file": up.filename,
                "markdown_path": f"/static/{md_name}",
                "chunk_index": i,
            })

        # compute embeddings
        embeddings = cm.embed(chunks)

        cm.add_documents(collection, ids=ids, documents=chunks, metadatas=metadatas, embeddings=embeddings)

        provenance.append({
            "file": up.filename,
            "original": f"/static/{up.filename}",
            "markdown": f"/static/{md_name}",
            "chunks": len(chunks),
        })
        total_added += len(chunks)

    return JSONResponse({"collection": collection, "added_chunks": total_added, "provenance": provenance})


@app.post("/chat")
async def chat(
    collection: str = Form(...),
    query: str = Form(...),
    top_k: int = Form(5),
    similarity_threshold: float = Form(0.75),
):
    """Query the collection, optionally refuse if no chunk meets threshold, else call LLM with retrieved context."""
    # embed query using nomic-embed-text (embedder)
    q_emb = cm.embed([query])[0]
    results = cm.query(collection, q_emb, top_k=top_k)

    # filter by threshold
    filtered = [r for r in results if r["score"] >= similarity_threshold]
    provenance = []
    if not filtered:
        return JSONResponse({
            "refusal": True,
            "reason": "No chunks meet similarity threshold",
            "provenance": provenance,
        })

    # Build prompt from templates
    system_prompt = "You are a helpful assistant that answers using provided context. If the answer is not in context, say you don't know."
    context_blocks = []
    for r in filtered:
        md_link = r["metadata"].get("markdown_path")
        provenance.append({
            "id": r["id"],
            "score": r["score"],
            "markdown": md_link,
            "chunk_index": r["metadata"].get("chunk_index"),
        })
        context_blocks.append(f"=== SOURCE {r['id']} (score={r['score']:.4f})\n{r['document']}\n")

    assembled_context = "\n\n".join(context_blocks)
    user_message = f"Use the following context to answer the question.\n\nContext:\n{assembled_context}\nQuestion: {query}\nAnswer concisely."

    # Call LLM
    model_name = os.getenv("MODEL", "qwen3:1.7b")
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
        temperature=0.0,
    )

    usage = getattr(resp, "usage", None)
    answer = resp.choices[0].message.content

    return JSONResponse({
        "refusal": False,
        "answer": answer,
        "provenance": provenance,
        
    })
