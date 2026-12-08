# hybrid-rag-eval

A RAG pipeline built evaluation-first: hybrid retrieval, a learned reranker, and an LLM step that has to cite a verbatim quote or say "I don't know".

Most RAG demos stop at "it answered my three test questions". This repo measures each stage on a public benchmark before adding the next one, and several "best practices" turned out not to pay off on this data.

## Setup

- **Corpus:** every paragraph of SQuAD v2 train + dev, **20,233 Wikipedia passages**.
- **Queries:** the **5,928 answerable dev questions**. The relevant passage is the one the question was written against. Dev questions never appear in training.
- **Unanswerable questions:** SQuAD v2 also has 5,945 questions written to look answerable from a passage that does not contain the answer. They are used to test the generator's abstention, not retrieval.

## Retrieval results (CPU only)

| System | Recall@1 | Recall@5 | Recall@20 | MRR@20 | ms / query |
|---|---|---|---|---|---|
| BM25 (own sparse-matrix implementation) | 0.737 | 0.889 | 0.943 | 0.805 | 1.0 |
| Dense, WordLlama static embeddings | 0.454 | 0.674 | 0.821 | 0.555 | 0.2 |
| RRF, equal weights | 0.598 | 0.822 | 0.938 | 0.698 | 1.3 |
| RRF, dense weight 0.2 | 0.682 | 0.880 | 0.949 | 0.769 | 1.3 |
| z-score fusion (BM25 + 0.3 × dense) | 0.743 | 0.894 | 0.950 | 0.810 | 1.3 |
| **fusion + LambdaMART reranker** | **0.787** | **0.914** | **0.957** | **0.844** | +1.7 |

95% bootstrap CI on the reranker's Recall@1: [0.776, 0.798].

![Recall@k](results/recall_at_k.png)

### What I took from it

1. **BM25 is a strong baseline on SQuAD.** Annotators wrote questions while reading the passage, so lexical overlap is high. BM25 gets the gold passage in the top 5 for 1,434 questions where the dense model misses it; the reverse happens 164 times.
2. **Textbook RRF made things worse.** With equal weights, fusing a strong and a weak retriever cost 14 points of Recall@1. RRF discards score margins, so a confident BM25 hit counts the same as a marginal one. Fusing per-query z-scores keeps that information and gives a small gain at every k. (The fusion weight was picked from 0.1 / 0.2 / 0.3, which all landed within 0.4 points of each other.)
3. **The reranker is where the gain is.** A LightGBM LambdaMART model over 22 features adds **+4.4 points of Recall@1** over the fusion and +5.0 over BM25. It was trained on 19k *train* questions and reranks the top 30 candidates. The features are BM25 and dense scores and ranks, IDF-weighted query coverage, best single-sentence coverage, bigram overlap, the minimum token window covering the query terms, and question type × passage cues (years, numbers). The ranks and relative scores carry most of the gain. Best-sentence coverage is the strongest of the content features, which makes sense: SQuAD answers sit in a single sentence.
4. **The reranker costs 1.7 ms per query on CPU.** A cross-encoder would probably score higher, but it needs a transformer forward pass for every (query, passage) pair. This is a cheap first step, and its errors can be explained from the features.

## Generation: cite or abstain

`rag/generate.py` gives the LLM the top-k passages, numbered, and asks for JSON:

```json
{"answer": "Denver Broncos", "citations": [2], "evidence": "The American Football Conference (AFC) champion Denver Broncos defeated ..."}
```

`answer: null` means "not in the passages". The pipeline then checks that the evidence string appears **verbatim** in a cited passage. If it does not (an invented quote, or a wrong citation), the answer is dropped and treated as an abstention. That turns "the model said it was grounded" into something the code actually checks.

`scripts/eval_answers.py` runs this on 100 answerable and 100 unanswerable SQuAD v2 questions, with the fusion retriever's top 3 passages as context. It reports EM / F1, how often the gold passage was in the context (so retrieval misses aren't blamed on the LLM), the abstention rate on unanswerable questions, and what the grounding check rejected.

### qwen2.5:3b, local, CPU

| | |
|---|---|
| gold passage in the top 3 | 92 / 100 |
| answerable: answered / EM / F1 | 62% / **0.43** / 0.48 |
| answerable: EM on the answers it did give | 0.69 |
| unanswerable: abstained (model or check) | **70 / 100** |
| answers dropped by the grounding check | 44 (25 on answerable questions, 19 on unanswerable) |
| invalid JSON | 5 / 200 |
| prompt size, latency | ~660 tokens, 25 s / question |

The first run gave an answer rate of 4%, which looked like a model that refuses everything. It wasn't. The model was quoting the passage header too: `"(Rhine) At the end of World War I..."` instead of `"At the end of World War I..."`. The verbatim check rejected 126 of 200 answers for that alone. The check now strips the `[n]` and `(Title)` the model copies from the prompt, and anything else still has to match the passage word for word. Lesson learned: look at the rejected outputs before reading the headline number.

What the check is worth, measured on the same 200 replies:

| | answer rate (answerable) | EM | unanswerable questions answered anyway |
|---|---|---|---|
| model output as is | 87% | 0.58 | 49 / 100 |
| with the grounding check | 62% | 0.43 | **30 / 100** |

It stops 19 hallucinated answers and costs 15 correct ones. That's a poor trade for a 3B model, and the reason is in the rejected rows. When the model invents an answer, it usually quotes a real sentence from the passage and then answers something that sentence doesn't support, so the quote passes. What the check mostly catches is sloppy quoting: two sentences stitched together, a light paraphrase, a citation pointing at the wrong passage. To catch the first kind, the check would have to test whether the quote supports the answer, not only whether it exists (see Limits).

The other lesson: on SQuAD v2 a 3B model can't tell "the passage is about this" from "the passage answers this". It answers 49% of the unanswerable questions when left alone. I'd want to see the same table for a larger model before deciding whether the check belongs in the pipeline.

Raw replies and per-question results are in `results/answers_qwen2.5_3b.json`. `--rescore` re-grades a saved run without calling the model again, which is how the numbers above were produced after fixing the check.

Two backends: **Claude** (Anthropic SDK) and any **OpenAI-compatible** endpoint, such as a local Ollama model.

```bash
ollama pull qwen2.5:3b
python scripts/eval_answers.py --backend openai --model qwen2.5:3b --n 200 --k 3
python scripts/eval_answers.py --rescore results/answers_qwen2.5_3b.json

export ANTHROPIC_API_KEY=...
python scripts/eval_answers.py --backend anthropic --model claude-haiku-5-5 --n 200 --k 3
```

## Run it

```bash
pip install -r requirements.txt
make all        # retrieval benchmark, reranker training, plot  (about 3 min on a laptop CPU)
make test
python scripts/ask.py --no-llm "Which NFL team won Super Bowl 50?"
python scripts/ask.py "Which NFL team won Super Bowl 50?"            # with Claude
```

The SQuAD files are downloaded into `data/` on first run.

To try a contextual embedding model instead of WordLlama:

```bash
pip install sentence-transformers
python scripts/eval_retrieval.py --st BAAI/bge-small-en-v1.5 \
  --st-query-prefix "Represent this sentence for searching relevant passages: "
```

## Layout

| Path | |
|---|---|
| `rag/corpus.py` | SQuAD v2 to passages + queries with relevance labels |
| `rag/retrievers.py` | BM25 (vectorised), dense, RRF, z-score fusion |
| `rag/encoders.py` | WordLlama and sentence-transformers backends |
| `rag/rerank.py` | candidate generation, 22 features, LambdaMART |
| `rag/generate.py` | prompt, JSON parsing, grounding check, Claude / OpenAI-compatible clients |
| `rag/metrics.py` | Recall@k, MRR, nDCG, bootstrap CI, SQuAD EM/F1 |
| `scripts/` | benchmarks, reranker training, CLI |
| `results/` | metrics JSON, trained model, plot |

## Limits

- SQuAD questions overlap lexically with their passages, which favours BM25. On real user questions (short, vague, paraphrased), dense retrieval matters more, and I would expect the fusion weight to move.
- One relevant passage per question. In real corpora several passages can be correct, so Recall@k here is a lower bound.
- The grounding check is string-based. It catches invented quotes, not a real quote used to support the wrong answer, and the qwen run above shows that the second case is the common one. An NLI model checking that the quote entails the answer would be the next step.
