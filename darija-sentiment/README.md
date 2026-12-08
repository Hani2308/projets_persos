# darija-sentiment

Sentiment analysis of Moroccan tweets, in Modern Standard Arabic and in **Darija** (Moroccan Arabic), on the public [MAC corpus](https://github.com/LeMGarouani/MAC): 18k annotated tweets labelled positive, negative, neutral or mixed.

Most Arabic NLP tooling is built for MSA, and most of what Moroccans actually write online is Darija: no fixed spelling, French and Amazigh loanwords, negation wrapped around the verb (ما...ش). I wanted to know three things:

1. How good is a properly validated classical baseline, and how much does the usual random split overstate it?
2. Which Arabic normalisation steps actually help?
3. Does a small LLM do better, and does showing it *similar* labelled Darija tweets close the dialect gap?

## A third of the corpus is duplicated

This is where the project started. My first baseline scored 0.75 macro-F1, which looked too good for four classes on noisy tweets, so I went looking.

5,755 of the 18,084 tweets (32%) repeat another tweet once the text is normalised, and 56 texts appear with conflicting labels. With a plain stratified random split, **46% of the test tweets also appear in the training set**.

| Same model (word + char TF-IDF, logistic regression) | macro-F1 |
|---|---|
| Random split on the raw corpus | 0.750 |
| Split after deduplication | **0.563** |

That's 19 points coming from the model remembering duplicates. Everything below uses the deduplicated corpus: 12,273 tweets, 80/20 stratified split, 2,455 test tweets.

## Classical baselines

| Model | macro-F1 [95% CI] | accuracy | MSA | Darija | fit |
|---|---|---|---|---|---|
| Majority class | 0.167 | 0.503 | 0.163 | 0.176 | |
| Word 1-2 grams, Complement NB | 0.524 | 0.688 | 0.538 | 0.485 | <1 s |
| Word 1-2 grams, logistic regression | 0.533 | 0.675 | 0.544 | 0.499 | |
| Char 2-5 grams, logistic regression | 0.562 | 0.704 | 0.573 | 0.528 | |
| Word + char, logistic regression | 0.563 [0.537, 0.589] | 0.709 | 0.575 | 0.527 | 10 s |
| **Word + char, linear SVM** | **0.565** [0.540, 0.593] | **0.720** | **0.576** | **0.536** | 1.4 s |

Character n-grams do the heavy lifting. Darija has no standard spelling and clitics attach to words (و، ال، ب، ما...ش), so "ما عجبنيش" and "ماعجبنيش" are two unrelated tokens for a word model but share most of their character pieces.

Darija comes out about 4 points harder than MSA, for every model.

"Mixed" is the weak class: F1 0.16 on 90 test tweets. It's rare, and honestly I'm not sure two annotators would agree on it. Positive is easy (F1 0.84); negative and neutral sit in between (0.65 / 0.61).

## Normalisation: measured, not assumed

`sentiment/normalize.py` has five steps, one function each: strip URLs, mentions and hashtag marks; remove diacritics and tatweel; unify letter variants (أ/إ/آ→ا, ى→ي, ة→ه, گ→ك…); squeeze repeated letters (زويييين → زويين); put spaces around emojis. Scored by 3-fold CV on the training split:

| | char LR | word LR |
|---|---|---|
| raw text | 0.554 ± 0.004 | 0.502 ± 0.004 |
| all steps | 0.553 ± 0.006 | **0.512** ± 0.004 |
| removing any single step (char LR) | 0.552 – 0.553 | |

It's worth one point for word features and nothing for character features, which already absorb spelling variation. I kept it in the pipeline because it's cheap and it helps the kNN example retrieval below, but I wouldn't claim it improves the best model.

## LLMs: zero-shot, few-shot, retrieved few-shot

`scripts/llm_eval.py` runs three prompting strategies on a stratified sample of the same test set, next to the baseline:

- **zero-shot**: label definitions only;
- **few-shot, random**: 8 labelled training tweets, at least one per class;
- **few-shot, kNN**: the 8 training tweets closest to the input (character TF-IDF, cosine). The model sees how the annotators labelled tweets in the same dialect and on the same topic.

I ran it with **qwen2.5:3b** through Ollama, on CPU, on 200 test tweets (129 MSA, 71 Darija). The baseline column is the logistic regression the API serves, scored on the same 200:

| qwen2.5:3b, 200 tweets | macro-F1 [95% CI] | MSA | Darija | input tokens / tweet | s / tweet |
|---|---|---|---|---|---|
| zero-shot | 0.500 [0.451, 0.547] | 0.537 | 0.425 | 136 | 1.8 |
| few-shot, random | 0.508 [0.452, 0.556] | 0.529 | 0.464 | 383 | 9.1 |
| few-shot, kNN | 0.522 [0.449, 0.604] | 0.490 | **0.578** | 332 | 7.3 |
| baseline (word + char LR) | **0.548** [0.471, 0.641] | **0.541** | 0.532 | – | ~0.001 |

What I take from it:

- **The 2 MB model still wins overall**, at a thousandth of the cost. A 3B model reading 330 tokens per tweet doesn't beat a TF-IDF model trained on this exact annotation style.
- **Retrieved examples do close the dialect gap.** On Darija, kNN few-shot goes from 0.425 (zero-shot) to 0.578, above the baseline. Random examples only get it to 0.464, so it's the *similarity* of the examples that matters, not their number. The catch: the Darija subset is only 71 tweets, so treat that row as a strong hint rather than a result.
- **Same picture on MSA, the other way round.** kNN examples slightly hurt MSA (0.537 → 0.490). My guess is that the nearest neighbours of a formal tweet are often news-style tweets labelled neutral, which pulls predictions towards neutral (neutral F1 drops from 0.57 to 0.49).
- **Nobody handles "mixed".** F1 0.00 to 0.14 for every system, on 7 tweets in the sample.

The practical design this points to: serve the classical model, and send only Darija tweets where its top probability is low to an LLM with kNN examples. I haven't built that router yet. Raw numbers are in `results/llm_qwen2.5_3b.json`.

```bash
# local, free
ollama pull qwen2.5:3b
python scripts/llm_eval.py --n 200 --backend openai --model qwen2.5:3b

# Claude
export ANTHROPIC_API_KEY=...
python scripts/llm_eval.py --n 600 --backend anthropic --model claude-haiku-5-5
```

## Serving

```bash
uvicorn serve:app --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"texts": ["الله يحفظك ويخليك", "حكومة فاشلة"]}'

docker build -t darija-sentiment . && docker run -p 8000:8000 darija-sentiment
```

The API serves the logistic regression rather than the SVM. It's 0.002 behind on macro-F1, but it returns probabilities, and those are what you need to route uncertain tweets to an LLM or a human.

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

## What's missing

MAC only has Darija in Arabic script. A lot of Moroccan social media is written in Latin script ("Arabizi": *3afak*, *bzaf*, *7ta*), which this model has never seen. The MYC corpus has both scripts and would be the next step, with a transliteration pass.

The tweets come from a fixed period. Vocabulary and topics drift, so a deployed model would need monitoring and some relabelling now and then.

The labels come from a single annotation pass, and the 56 conflicting duplicates suggest some label noise. That puts a ceiling on any score here.

Data: MAC corpus by Garouani & Kharroubi (2021). Please cite their work if you use it.
