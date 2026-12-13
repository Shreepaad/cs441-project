from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve

from evaluate import MODELS

OUTPUT = Path("outputs/figures/pr_curves.png")
SHOWN = {
    "Logistic regression (temporal)": "#257de0",
    "Random forest (temporal)": "#f47230",
    "XGBoost (temporal)": "#00b894",
}

fig, ax = plt.subplots(figsize=(7, 5))
for name, color in SHOWN.items():
    path, load_split = MODELS[name]
    features, target = load_split("test")
    scores = joblib.load(path)["pipeline"].predict_proba(features)[:, 1]
    precision, recall, _ = precision_recall_curve(target, scores)
    ap = average_precision_score(target, scores)
    ax.plot(recall, precision, color=color, linewidth=2, label=f"{name.split(' (')[0]} (AP {ap:.3f})")

ax.axhline(target.mean(), color="#666666", linestyle="--", linewidth=1, label=f"Random guessing ({target.mean():.3f})")
ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1), title="Precision and recall on the 2025 test set (temporal models)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e6e6e6")
ax.legend(frameon=False)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUTPUT}")
