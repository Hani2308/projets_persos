"""Compare LLM prompting strategies with the classical baseline on the same test tweets.

    export ANTHROPIC_API_KEY=...
    python scripts/llm_eval.py --n 600 --backend anthropic --model claude-haiku-5-5
    python scripts/llm_eval.py --n 600 --backend openai --model qwen2.5:7b      # local, via Ollama
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentiment import data, llm
from sentiment.normalize import normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--backend", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--modes", default="zero_shot,few_shot_random,few_shot_knn")
    args = ap.parse_args()

    train, test = data.split(data.dedupe(data.load_raw()))
    # stratified sample, keeping the label distribution of the test set
    sample, _ = train_test_split(test, train_size=args.n, stratify=test["label"], random_state=0)
    selector = llm.ExampleSelector(train["text"], train["label"], k=args.k)
    client = llm.Claude(args.model) if args.backend == "anthropic" else llm.OpenAICompatible(args.model)

    baseline = joblib.load(ROOT / "results" / "model.joblib")
    results = {"n": len(sample), "model": args.model,
               "baseline_word_char_lr": round(f1_score(sample["label"], baseline.predict(sample["text"].map(normalize)), average="macro"), 3)}
    rows = []
    for mode in args.modes.split(","):
        preds, tok_in, tok_out, t0 = [], 0, 0, time.perf_counter()
        for text in sample["text"]:
            ex = None if mode == "zero_shot" else (selector.random(text) if mode == "few_shot_random" else selector.knn(text))
            raw, ti, to = client(llm.build_messages(text, ex))
            preds.append(llm.parse_label(raw) or "neutral")
            tok_in, tok_out = tok_in + ti, tok_out + to
        s = sample.assign(pred=preds)
        results[mode] = {
            "macro_f1": round(f1_score(s["label"], s["pred"], average="macro"), 3),
            "macro_f1_darija": round(f1_score(s[s.variety == "dialectal"]["label"], s[s.variety == "dialectal"]["pred"], average="macro"), 3),
            "macro_f1_msa": round(f1_score(s[s.variety == "standard"]["label"], s[s.variety == "standard"]["pred"], average="macro"), 3),
            "input_tokens_per_tweet": round(tok_in / len(s)), "output_tokens_per_tweet": round(tok_out / len(s)),
            "seconds_per_tweet": round((time.perf_counter() - t0) / len(s), 2),
        }
        rows.append(s.assign(mode=mode))
        print(mode, results[mode])
    print(json.dumps(results, indent=2))
    tag = args.model.replace("/", "_").replace(":", "_")
    (ROOT / "results" / f"llm_{tag}.json").write_text(json.dumps(results, indent=2))
    pd.concat(rows).to_csv(ROOT / "results" / f"llm_{tag}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
