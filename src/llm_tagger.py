"""LLM tagger: tag a social post with one emotion using a codebook prompt.

Two backends, both free to run:

  local   (default) llama.cpp with an open-weight GGUF model, CPU only, no key
  openai  any OpenAI-compatible endpoint (Ollama, llama.cpp server, Groq, OpenAI)

Usage:
    python -m src.llm_tagger --input data/val.parquet --out results/llm_val.jsonl
    python -m src.llm_tagger --input data/val.parquet --out results/llm_val.jsonl \
        --backend openai --base-url http://localhost:11434/v1 --model qwen2.5:1.5b-instruct
"""
import argparse
import json
import os
import time

import pandas as pd

LABELS = ["anger", "joy", "optimism", "sadness"]

CODEBOOK = (
    "anger = irritation, frustration, annoyance, disgust or contempt aimed at someone or "
    "something. Includes insults, swearing used aggressively, and complaints about a person, "
    "company or situation.\n"
    "joy = happiness, amusement, pleasure, gratitude, affection, or excitement about something "
    "happening now or that just happened.\n"
    "optimism = hope, anticipation, confidence or encouragement about the future, or a wish for "
    "how things could turn out.\n"
    "sadness = sorrow, loss, disappointment, grief, loneliness, exhaustion or resignation."
)

SYSTEM = (
    "You tag social media posts with the emotion the writer expresses. Choose exactly one tag.\n\n"
    + CODEBOOK
    + "\n\nReply with the tag only, lowercase, one word: anger, joy, optimism or sadness."
)

# Eight examples, two per class, kept short so the prompt stays cheap.
SHOTS = [
    ("@user broadband is shocking, regretting signing up now #angry", "anger"),
    ("No but that's so cute. Atsu was probably shy about photos but cherry helped her out uwu", "joy"),
    ("I hope this week turns around. Tomorrow is a new start and I'm going to make it count.", "optimism"),
    ("it's pretty depressing when u hit pan on ur favourite highlighter", "sadness"),
    ("my fucking phone wont charge and i have 3% battery. brilliant design samsung", "anger"),
    ("just got home from the concert and i cant stop smiling, best night", "joy"),
    ("fingers crossed the results come out friday, i think i did enough to pass", "optimism"),
    ("said goodbye to my dog today. the house feels so empty without him", "sadness"),
]


def build_messages(text: str):
    messages = [{"role": "system", "content": SYSTEM}]
    for example, label in SHOTS:
        messages.append({"role": "user", "content": f"Post: {example}"})
        messages.append({"role": "assistant", "content": label})
    messages.append({"role": "user", "content": f"Post: {text}\nTag:"})
    return messages


def parse_label(raw: str):
    text = (raw or "").strip().lower()
    for label in LABELS:
        if text.startswith(label):
            return label
    for label in LABELS:
        if label in text:
            return label
    return None


def make_local(model_path: str, n_ctx: int = 2048):
    from llama_cpp import Llama  # imported lazily so the openai backend needs no llama.cpp

    llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=os.cpu_count() or 4, verbose=False)

    def call(messages):
        return llm.create_chat_completion(messages=messages, max_tokens=6, temperature=0)[
            "choices"][0]["message"]["content"]

    return call


def make_openai(base_url: str, model: str, api_key: str | None = None):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "local"))

    def call(messages):
        resp = client.chat.completions.create(model=model, messages=messages, max_tokens=6, temperature=0)
        return resp.choices[0].message.content

    return call


def tag_dataframe(df: pd.DataFrame, call, out_path: str, limit: int = 0) -> pd.DataFrame:
    rows = []
    started = time.time()
    with open(out_path, "w") as handle:
        for i, row in df.iterrows():
            if limit and len(rows) >= limit:
                break
            raw = call(build_messages(row["text"]))
            record = {"i": int(i), "text": row["text"], "gold": int(row["label"]),
                      "pred": parse_label(raw), "raw": raw}
            rows.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if len(rows) % 50 == 0:
                elapsed = time.time() - started
                print(f"{len(rows)} tagged, {elapsed / len(rows):.2f}s per post", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="parquet/csv with text and label columns")
    parser.add_argument("--out", required=True, help="JSONL output path")
    parser.add_argument("--backend", choices=["local", "openai"], default="local")
    parser.add_argument("--model-path", default="models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", default="qwen2.5:1.5b-instruct")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input)
    call = make_local(args.model_path) if args.backend == "local" else make_openai(args.base_url, args.model)
    tag_dataframe(df, call, args.out, limit=args.limit)


if __name__ == "__main__":
    main()
