#!/usr/bin/env python3
import os
import json
import re

from tqdm import tqdm
from unidecode import unidecode
from transformers import AutoTokenizer

BASE_DIR = "/home/omkar/datasets"
IN_PATH = os.path.join(BASE_DIR, "aura_mental_health_dataset.jsonl")
OUT_PATH = os.path.join(BASE_DIR, "aura_cleaned_dataset.jsonl")

tokenizer_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

def log(msg: str):
    print(f"[clean] {msg}")

_url_re = re.compile(r"https?://\S+|www\.\S+")
_email_re = re.compile(r"\S+@\S+")
_multi_space_re = re.compile(r"\s+")

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unidecode(text)                      # normalize accents/emojis
    text = text.strip()
    text = _url_re.sub("[link]", text)          # mask URLs
    text = _email_re.sub("[email]", text)       # mask emails
    text = text.replace("\r", " ")
    text = _multi_space_re.sub(" ", text)       # collapse spaces
    return text.strip()

def main():
    log(f"Input:  {IN_PATH}")
    log(f"Output: {OUT_PATH}")

    total = 0
    kept = 0

    with open(IN_PATH, "r", encoding="utf-8") as fin, \
         open(OUT_PATH, "w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Cleaning"):
            total += 1
            ex = json.loads(line)

            ctx = clean_text(ex.get("context", ""))
            rsp = clean_text(ex.get("response", ""))
            src = ex.get("source", "")

            if not ctx or not rsp:
                continue

            # tokenize (for length check / stats)
            ctx_tokens = tokenizer.encode(ctx, add_special_tokens=True)
            rsp_tokens = tokenizer.encode(rsp, add_special_tokens=True)

            ctx_len = len(ctx_tokens)
            rsp_len = len(rsp_tokens)

            # filter: remove very short and very long exchanges
            if ctx_len < 5 or rsp_len < 5:
                continue
            if ctx_len > 256 or rsp_len > 256:
                continue

            cleaned = {
                "source": src,
                "context": ctx,
                "response": rsp,
                "context_len": ctx_len,
                "response_len": rsp_len,
            }

            fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
            kept += 1

    log(f"Total lines read:  {total}")
    log(f"Total samples kept: {kept}")

if __name__ == "__main__":
    main()
