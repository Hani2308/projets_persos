import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
ranks = dict(np.load(R / "ranks.npz"))
curves = {
    "BM25": ranks["bm25"],
    "Dense (WordLlama)": ranks["dense_wordllama-256"],
    "RRF, equal weights": ranks["rrf(bm25+dense_wordllama-256)"],
    "z-score fusion": ranks["zfusion(bm25+0.3*dense_wordllama-256)"],
    "fusion + LambdaMART": np.load(R / "ranks_reranked.npy"),
}
ks = np.arange(1, 21)
fig, ax = plt.subplots(figsize=(7, 4.2))
for name, r in curves.items():
    rec = [np.mean((r > 0) & (r <= k)) for k in ks]
    ax.plot(ks, rec, marker="o", ms=3, lw=2 if "Lambda" in name else 1.3, label=name)
ax.set_xlabel("k (passages given to the LLM)")
ax.set_ylabel("Recall@k")
ax.set_xticks([1, 3, 5, 10, 15, 20])
ax.set_ylim(0.4, 1.0)
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("SQuAD v2 dev, 5,928 questions vs 20,233 passages")
fig.tight_layout()
fig.savefig(R / "recall_at_k.png", dpi=150)
print(json.dumps({n: round(float(np.mean(r == 1)), 3) for n, r in curves.items()}, indent=1))
