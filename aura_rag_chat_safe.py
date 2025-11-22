#!/usr/bin/env python3
import os
import json

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
import torch

BASE_DIR = "/home/omkar/datasets"
INDEX_DIR = os.path.join(BASE_DIR, "aura_rag_index_cleaned")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")

USE_GENERATION = True
GEN_MODEL_NAME = "distilgpt2"

EMOTION_MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

def log(msg: str):
    print(f"[aura] {msg}")

# ---------- safety layer ----------

CRISIS_KEYWORDS = [
    "kill myself", "killing myself", "suicide", "suicidal",
    "end my life", "end it all",
    "self harm", "self-harm", "cut myself", "cutting myself",
    "i don't want to live", "dont want to live",
    "i want to die", "want to die",
]

def is_crisis_message(text: str) -> bool:
    t = text.lower()
    for kw in CRISIS_KEYWORDS:
        if kw in t:
            return True
    return False

CRISIS_RESPONSE = (
    "I'm really glad you reached out. What you're describing sounds very serious, "
    "and your safety is the most important thing right now.\n\n"
    "I’m not a substitute for professional or emergency help. "
    "If you are in immediate danger or thinking about harming yourself, "
    "please contact your local emergency number, or a crisis helpline right away.\n\n"
    "If you can, consider talking to someone you trust nearby, and reaching out to "
    "a licensed mental health professional as soon as possible."
)

# ---------- RAG index + embeddings ----------

def load_index_and_meta():
    if not os.path.isfile(INDEX_PATH) or not os.path.isfile(META_PATH):
        raise RuntimeError("Index or metadata not found. Run build_rag_index_cleaned.py first.")

    log("Loading FAISS index...")
    index = faiss.read_index(INDEX_PATH)

    log("Loading metadata...")
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return index, meta["contexts"], meta["responses"], meta["sources"]

def make_retriever():
    log("Loading embedding model (all-MiniLM-L6-v2) for queries...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index, contexts, responses, sources = load_index_and_meta()

    def retrieve(query: str, k: int = 5):
        q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        D, I = index.search(q_emb, k)
        hits = []
        for score, idx in zip(D[0], I[0]):
            hits.append({
                "score": float(score),
                "context": contexts[idx],
                "response": responses[idx],
                "source": sources[idx],
            })
        return hits

    return retrieve

# ---------- emotion detection layer ----------

def load_emotion_model():
    log(f"Loading emotion model: {EMOTION_MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(EMOTION_MODEL_NAME)
    mdl = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL_NAME)
    id2label = mdl.config.id2label
    return tok, mdl, id2label

def detect_emotion(emotion_tokenizer, emotion_model, id2label, text: str):
    inputs = emotion_tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = emotion_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
    top_id = int(torch.argmax(probs))
    label = id2label[top_id]
    score = float(probs[top_id])
    return label, score

# ---------- optional generation model ----------

def load_generation_model():
    log(f"Loading generation model: {GEN_MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
    mdl = AutoModelForCausalLM.from_pretrained(GEN_MODEL_NAME)
    return tok, mdl

def generate_reply(tokenizer, model, user_text: str, base_response: str, emotion: str, max_new_tokens: int = 80) -> str:
    prompt = (
        "You are a calm, supportive mental health assistant.\n"
        f"The user's primary emotion is: {emotion}.\n"
        "You also have an example of how a counselor responded in a similar situation.\n\n"
        f"User: {user_text}\n\n"
        f"Example counselor reply: {base_response}\n\n"
        "Write a brief, warm, empathetic reply for the user. "
        "Acknowledge their emotion, and offer gentle support. "
        "Do not mention that you used an example or dataset.\n\n"
        "Assistant:"
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        pad_token_id=tokenizer.eos_token_id,
    )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Assistant:" in full:
        return full.split("Assistant:", 1)[1].strip()
    return full.strip()

# ---------- chat loop ----------

def chat_loop():
    retrieve = make_retriever()
    emo_tok = emo_model = emotion_id2label = None
    gen_tokenizer = gen_model = None

    emo_tok, emo_model, emotion_id2label = load_emotion_model()
    if USE_GENERATION:
        gen_tokenizer, gen_model = load_generation_model()

    print("AURA 💙 (Emotion + RAG + Safety)")
    print("Type 'exit' to quit.\n")

    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            print("AURA: Thank you for talking with me. Take care of yourself 💙")
            break
        if not user:
            continue

        if is_crisis_message(user):
            print("\nAURA (safety response):")
            print(CRISIS_RESPONSE)
            print()
            continue

        emotion_label, emotion_score = detect_emotion(emo_tok, emo_model, emotion_id2label, user)

        hits = retrieve(user, k=5)
        best = hits[0]
        base_response = best["response"]
        final_reply = base_response

        if USE_GENERATION and gen_tokenizer is not None and gen_model is not None:
            try:
                final_reply = generate_reply(
                    gen_tokenizer,
                    gen_model,
                    user,
                    base_response,
                    emotion_label,
                )
            except Exception as e:
                log(f"generation failed, falling back to retrieved: {e}")
                final_reply = base_response

        print("\nAURA:")
        print(final_reply)
        print(f"  [emotion: {emotion_label} ({emotion_score:.2f}), "
              f"matched source: {best['source']}, score={best['score']:.3f}]\n")

if __name__ == "__main__":
    chat_loop()
