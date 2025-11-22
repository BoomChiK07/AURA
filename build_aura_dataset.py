#!/usr/bin/env python3
import os, json, glob
import pandas as pd

BASE_DIR = "/home/omkar/datasets"
OUT_PATH = os.path.join(BASE_DIR, "aura_mental_health_dataset.jsonl")

def log(msg): print(f"[build] {msg}")
def file_exists(p): return os.path.isfile(p)
def dir_exists(p): return os.path.isdir(p)

def append_sample(samples, source, context, response, extra=None):
    context, response = (context or "").strip(), (response or "").strip()
    if not context or not response:
        return
    s = {"source": source, "context": context, "response": response}
    if extra:
        s["extra"] = extra
    samples.append(s)

def load_empatheticdialogues(samples):
    d = os.path.join(BASE_DIR, "empatheticdialogues")
    if not dir_exists(d):
        log("EmpatheticDialogues dir not found, skipping.")
        return
    for name in ("train.csv", "valid.csv", "test.csv"):
        path = os.path.join(d, name)
        if not file_exists(path):
            continue
        log(f"EmpatheticDialogues: {path}")
        try:
            df = pd.read_csv(
                path,
                engine="python",         # more tolerant parser
                on_bad_lines="skip"      # skip broken rows
            )
        except Exception as e:
            log(f"  failed {e}")
            continue
        cols = df.columns
        if "context" in cols and "utterance" in cols:
            for _, r in df.iterrows():
                ctx = str(r.get("context", ""))
                rsp = str(r.get("utterance", ""))
                emo = str(r.get("emotion", "")) if "emotion" in cols else ""
                extra = {"emotion": emo} if emo else None
                append_sample(samples, "empatheticdialogues", ctx, rsp, extra)
        else:
            log(f"  unexpected columns: {list(cols)}")

def load_esconv(samples):
    base = os.path.join(BASE_DIR, "Emotional-Support-Conversation")
    if not dir_exists(base):
        log("ESConv dir not found, skipping.")
        return

    candidates = [
        os.path.join(base, "ESConv.json"),
        os.path.join(base, "data", "ESConv.json"),
    ]
    path = next((c for c in candidates if file_exists(c)), None)
    if not path:
        log("ESConv.json not found, skipping.")
        return

    log(f"ESConv: {path}")
    try:
        data = json.load(open(path, "r", encoding="utf-8"))
    except Exception as e:
        log(f"  failed {e}")
        return

    if isinstance(data, dict):
        dialogues = data.get("data") or data.get("dialogues") or []
    else:
        dialogues = data

    if not isinstance(dialogues, list):
        log("  ESConv format not list-like, skipping.")
        return

    before = len(samples)

    for dial in dialogues:
        turns = dial.get("dialog") or dial.get("conversation") or dial.get("utterances") or []
        if not isinstance(turns, list) or len(turns) < 2:
            continue

        for i in range(len(turns) - 1):
            cur, nxt = turns[i], turns[i + 1]

            sc = str(cur.get("speaker", "") or cur.get("role", "")).strip().lower()
            sn = str(nxt.get("speaker", "") or nxt.get("role", "")).strip().lower()

            tc = cur.get("text") or cur.get("utterance") or cur.get("content") or ""
            tn = nxt.get("text") or nxt.get("utterance") or nxt.get("content") or ""

            tc, tn = (tc or "").strip(), (tn or "").strip()
            if not tc or not tn:
                continue

            # simple rule: only pair when speakers differ
            if sc and sn and sc == sn:
                continue

            extra = {"problem_type": dial.get("problem_type", "")}
            append_sample(samples, "esconv", tc, tn, extra)

    added = len(samples) - before
    log(f"  ESConv added {added} samples")


def load_counsel_chat(samples):
    base = os.path.join(BASE_DIR, "counsel-chat")
    if not dir_exists(base):
        log("CounselChat dir not found, skipping.")
        return
    csvs = glob.glob(os.path.join(base, "**", "*.csv"), recursive=True)
    if not csvs:
        log("No CounselChat CSVs found, skipping.")
        return
    for path in csvs:
        log(f"CounselChat: {path}")
        try:
            df = pd.read_csv(path)
        except Exception as e:
            log(f"  failed {e}")
            continue
        cols = [c.lower() for c in df.columns]
        def pick(*names):
            for n in names:
                if n in cols:
                    return df.columns[cols.index(n)]
            return None
        q_col = pick("questiontext", "question", "title", "prompt")
        a_col = pick("answertext", "answer", "response")
        if not q_col or not a_col:
            log(f"  could not infer Q/A cols in {path}, cols={list(df.columns)}")
            continue
        for _, r in df.iterrows():
            append_sample(samples, "counselchat", str(r.get(q_col, "")), str(r.get(a_col, "")))

def load_annomi(samples):
    annomi_dir = os.path.join(BASE_DIR, "AnnoMI")
    if not dir_exists(annomi_dir):
        log("AnnoMI dir not found, skipping.")
        return

    simple_path = os.path.join(annomi_dir, "AnnoMI-simple.csv")
    full_path   = os.path.join(annomi_dir, "AnnoMI-full.csv")

    paths = []
    if file_exists(simple_path):
        paths.append((simple_path, "annomi_simple"))
    if file_exists(full_path):
        paths.append((full_path, "annomi_full"))

    if not paths:
        log("AnnoMI CSVs not found inside AnnoMI/, skipping.")
        return

    for path, tag in paths:
        log(f"AnnoMI: {path}")
        try:
            df = pd.read_csv(
                path,
                engine="python",
                on_bad_lines="skip"
            )
        except Exception as e:
            log(f"  failed {e}")
            continue

        cols = {c.lower(): c for c in df.columns}
        needed = ("transcript_id", "utterance_id", "interlocutor", "utterance_text")
        if not all(n in cols for n in needed):
            log(f"  missing expected cols in {path}, got {list(df.columns)}")
            continue

        tid_col = cols["transcript_id"]
        uid_col = cols["utterance_id"]
        spk_col = cols["interlocutor"]
        txt_col = cols["utterance_text"]

        df = df[[tid_col, uid_col, spk_col, txt_col]].dropna(subset=[txt_col])
        df = df.sort_values([tid_col, uid_col])

        grouped = df.groupby(tid_col)
        for _, g in grouped:
            rows = list(g.to_dict("records"))
            for i in range(len(rows) - 1):
                r1, r2 = rows[i], rows[i + 1]
                s1 = str(r1[spk_col]).strip().lower()
                s2 = str(r2[spk_col]).strip().lower()
                t1 = str(r1[txt_col])
                t2 = str(r2[txt_col])
                if ("client" in s1 or "patient" in s1) and ("therap" in s2 or "counsel" in s2):
                    append_sample(samples, tag, t1, t2)

def main():
    log(f"Base directory: {BASE_DIR}")
    samples = []
    load_empatheticdialogues(samples)
    load_esconv(samples)
    load_counsel_chat(samples)
    load_annomi(samples)
    log(f"Total samples: {len(samples)}")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for ex in samples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    log(f"Saved to: {OUT_PATH}")
if __name__ == "__main__":
    main()
