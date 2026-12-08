# darija-sentiment

Sentiment analysis of Moroccan tweets, in Modern Standard Arabic and in **Darija** (Moroccan Arabic), on the public [MAC corpus](https://github.com/LeMGarouani/MAC) (18k annotated tweets: positive / negative / neutral / mixed).

Three questions:
1. How good is a properly validated classical baseline, and how badly does the usual random split overstate it?
2. Which Arabic text normalisation steps actually help?
3. Do LLMs beat it, and does showing them *similar* labelled Darija tweets (retrieved few-shot) close the dialect gap?

## 1. A third of the corpus is duplicated

5,755 of the 18,084 tweets (32%) repeat another tweet once the text is normalised, and 56 texts appear with conflicting labels. With a plain stratified random split, **46% of the test tweets also appear in the training set**.

| Same model (word + char TF-IDF, logistic regression) | macro-F1 |
|---|---|
| Random split on the raw corpus | 0.750 |
| Split after deduplication | **0.563** |

That is 19 points of macro-F1 that come only from the model memorising duplicates. Everything below uses the deduplicated corpus (12,273 tweets, 80/20 stratified split, 2,455 test tweets).

## 2. Classical baselines

| Model | macro-F1 [95% CI] | accuracy | MSA | Darija | fit |
|---|---|---|---|---|---|
| Majority class | 0.167 | 0.503 | 0.163 | 0.176 | |
| Word 1-2 grams, Complement NB | 0.524 | 0.688 | 0.538 | 0.485 | <1 s |
| Word 1-2 grams, logistic regression | 0.533 | 0.675 | 0.544 | 0.499 | |
| Char 2-5 grams, logistic regression | 0.562 | 0.704 | 0.573 | 0.528 | |
| Word + char, logistic regression | 0.563 [0.537, 0.589] | 0.709 | 0.575 | 0.527 | 10 s |
| **Word + char, linear SVM** | **0.565** [0.540, 0.593] | **0.720** | **0.576** | **0.536** | 1.4 s |

- **Character n-grams carry the result.** Darija has no standard spelling, and clitics stick to words (و، ال، ب، ما...ش). Character n-grams match the pieces, where word n-grams need the exact form.
- **Darija is about 4 points harder than MSA** for every model.
- **"Mixed" is the weak class** (F1 0.16, 90 test tweets). It is rare, and its definition is subjective. Positive is easy (F1 0.84); negative and neutral are in between (0.65 / 0.61).

## 3. Normalisation: measure it, don't assume it

`sentiment/normalize.py` has five steps: removing URLs, mentions and hashtag marks; removing diacritics and tatweel; unifying letter variants (أ/إ/آ→ا, ى→ي, ة→ه, گ→ك…); squeezing letter repetitions (زويييين → زويين); and spacing out emojis. Measured by 3-fold CV on the training split:

| | char LR | word LR |
|---|---|---|
| raw text | 0.554 ± 0.004 | 0.502 ± 0.004 |
| all steps | 0.553 ± 0.006 | **0.512** ± 0.004 |
| removing any single step (char LR) | 0.552 – 0.553 | |

Normalisation is worth +1 point for word features and **nothing** for character features, which already absorb spelling variation. I keep it in the pipeline because it is cheap and it helps the LLM few-shot retrieval, but I would not claim it improves the best model.

## 4. LLMs (zero-shot, few-shot, retrieved few-shot)

`scripts/llm_eval.py` runs three prompting strategies on a stratified sample of the same test set, next to the baseline:

- **zero-shot**: label definitions only;
- **few-shot, random**: 8 labelled training tweets, at least one per class;
- **few-shot, kNN**: the 8 training tweets most similar to the input (character TF-IDF cosine). The model sees how the annotators labelled tweets in the same dialect, on the same topic.

It reports macro-F1 overall and per variety (MSA / Darija), tokens per tweet and latency. Two backends: Claude, or any OpenAI-compatible endpoint (a local Ollama model works).

```bash
export ANTHROPIC_API_KEY=...
python scripts/llm_eval.py --n 600 --backend anthropic --model claude-haiku-5-5

ollama pull qwen2.5:7b
python scripts/llm_eval.py --n 600 --backend openai --model qwen2.5:7b
```

What I want to find out: whether retrieved examples close the MSA/Darija gap, and what each macro-F1 point costs in tokens compared with a 2 MB model that answers in about a millisecond on CPU.

## Serving

```bash
uvicorn serve:app --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"texts": ["الله يحفظك ويخليك", "حكومة فاشلة"]}'

docker build -t darija-sentiment . && docker run -p 8000:8000 darija-sentiment
```

The API serves the logistic regression rather than the SVM. It is 0.002 below on macro-F1, but it returns probabilities, so a caller can route low-confidence tweets (for example to the LLM, or to a human).

## Run it

```bash
pip install -r requirements.txt
python scripts/benchmark.py     # dedup, split, 6 models, saves results/model.joblib  (~1 min)
python scripts/ablation.py      # normalisation ablation (~30 s)
pytest -q
```

## Layout

| Path | |
|---|---|
| `sentiment/data.py` | loading, deduplication, split |
| `sentiment/normalize.py` | Arabic / Darija normalisation, one function per step |
| `sentiment/models.py` | TF-IDF pipelines |
| `sentiment/llm.py` | prompts, kNN example selection, Claude and OpenAI-compatible clients |
| `scripts/` | benchmark, ablation, LLM evaluation |
| `serve.py`, `Dockerfile` | FastAPI service |

## Limits

- MAC covers Darija in Arabic script only. A lot of Moroccan social media is written in Latin script ("Arabizi": *3afak*, *bzaf*, *7ta*), which this model has never seen. Next step: the MYC corpus, which has both scripts, and a transliteration step.
- The tweets were collected over a fixed period: vocabulary and topics drift, so a deployed model would need monitoring and periodic relabelling.
- The labels come from a single annotation pass; the 56 conflicting duplicates suggest some label noise, which caps achievable scores.

Data: MAC corpus by Garouani & Kharroubi (2021). Please cite their work if you use it.
