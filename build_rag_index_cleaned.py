#!/usr/bin/env python3
import os, json
from typing import List

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss

BASE_DIR = "/home/omkar/datasets"
DATA_PATH = os.path.join(BASE_DIR, "aura_cleaned_dataset.jsonl")
INDEX_DIR = os.path.join(BASE_DIR, "aura_rag_index_cleaned")
os.makedirs(INDEX_DIR, exist_ok=True)

def log(msg): print(f"[rag-build] {msg}")

def load_samples(path: str):
    ctxs: List[str] = []
    rsps: List[str] = []
    srcs: List[str] = []
    log(f"Loading cleaned samples from {path}")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            c = (ex.get("context") or "").strip()
            r = (ex.get("response") or "").strip()
            s = (ex.get("source") or "").strip()
            if not c or not r:
                continue
            ctxs.append(c)
            rsps.append(r)
            srcs.append(s)
    log(f"Loaded {len(ctxs)} (context, response) pairs")
    return ctxs, rsps, srcs

def build_index(ctxs: List[str]):
    log("Loading embedding model (all-MiniLM-L6-v2)")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    log("Encoding contexts into embeddings...")
    embs = model.encode(
        ctxs,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    dim = embs.shape[1]
    log(f"Embedding shape: {embs.shape}, dim={dim}")
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    log(f"FAISS index built with {index.ntotal} vectors")
    return index

def main():
    ctxs, rsps, srcs = load_samples(DATA_PATH)
    index = build_index(ctxs)
    index_path = os.path.join(INDEX_DIR, "faiss.index")
    meta_path  = os.path.join(INDEX_DIR, "metadata.json")
    log(f"Saving FAISS index to {index_path}")
    faiss.write_index(index, index_path)
    log(f"Saving metadata to {meta_path}")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"contexts": ctxs, "responses": rsps, "sources": srcs}, f, ensure_ascii=False)
    log("Done.")

if __name__ == "__main__":
    main()
