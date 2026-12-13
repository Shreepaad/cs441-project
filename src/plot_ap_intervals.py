from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT = Path("outputs/figures/ap_intervals.png")
BASELINE = 0.162

# Test AP and 95% interval for each model, copied from the output of src/evaluate.py.
RESULTS = [
    ("Logistic regression (random)", 0.277, 0.266, 0.290),
    ("Logistic regression (temporal)", 0.275, 0.263, 0.289),
    ("Random forest (temporal)", 0.273, 0.253, 0.298),
    ("Random forest (random)", 0.270, 0.250, 0.294),
    ("XGBoost (random)", 0.262, 0.240, 0.289),
    ("XGBoost (temporal)", 0.258, 0.238, 0.284),
]

fig, ax = plt.subplots(figsize=(7, 3.5))
for row, (name, ap, low, high) in enumerate(reversed(RESULTS)):
    ax.plot([low, high], [row, row], color="#257de0", linewidth=2)
    ax.plot(ap, row, "o", color="#257de0", markersize=8)

ax.axvline(BASELINE, color="#666666", linestyle="--", linewidth=1)
ax.text(BASELINE + 0.002, len(RESULTS) - 0.5, "Random guessing", color="#666666", va="center")
ax.set_yticks(range(len(RESULTS)), [name for name, *_ in reversed(RESULTS)])
ax.set(xlabel="Average precision on 2025 (dot) with 95% interval", xlim=(0.15, 0.31), ylim=(-0.6, len(RESULTS) - 0.2))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e6e6e6")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUTPUT}")
