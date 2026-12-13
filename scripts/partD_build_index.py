from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.support_assistant import COLLECTION_NAME, LocalEmbedder

HELP_CENTER_PATH = Path("data/help_center.json")
CHROMA_DIR = Path("chroma_store")


def main() -> None:
    docs: List[dict] = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    indexed_strings = [f"{d['doc_id']}: {d['text']}" for d in docs]

    max_raw_len = max(len(d["text"]) for d in docs)
    max_indexed_len = max(len(s) for s in indexed_strings)

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    chunk_counts = [len(splitter.split_text(s)) for s in indexed_strings]
    assert all(c == 1 for c in chunk_counts), f"Expected every doc to remain 1 chunk, got {chunk_counts}"

    embedder = LocalEmbedder()
    vecs = embedder.encode(indexed_strings)
    assert vecs.ndim == 2 and vecs.shape[0] == len(docs)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Embedding norm check failed: {norms}"

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

    ids = [d["doc_id"] for d in docs]
    metadatas = [{"category": d["doc_id"].split("-")[1]} for d in docs]
    collection.add(
        ids=ids,
        documents=indexed_strings,
        embeddings=vecs.tolist(),
        metadatas=metadatas,
    )

    # Metadata-restricted demonstration query (category == "RF" for refund policies)
    q_vec = embedder.encode(["how do I get a refund for a cancelled or missing item order?"])[0].tolist()
    filtered = collection.query(
        query_embeddings=[q_vec],
        n_results=2,
        where={"category": "RF"},
        include=["documents", "distances", "metadatas"],
    )

    print(f"Indexed docs: {collection.count()} | dim: {vecs.shape[1]} | embedder: {embedder.backend}")
    print(f"Max length -> raw text: {max_raw_len}, indexed string: {max_indexed_len}, chunks per doc: {set(chunk_counts)}")
    print("Metadata filter query (category='RF'):")
    for did, dtxt, dist in zip(filtered["ids"][0], filtered["documents"][0], filtered["distances"][0]):
        print(f"  - {did} (cos_sim={1.0 - float(dist):.4f}): {dtxt}")


if __name__ == "__main__":
    main()