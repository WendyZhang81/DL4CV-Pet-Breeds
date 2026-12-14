import numpy as np, csv
import matplotlib.pyplot as plt
from pathlib import Path

r = Path("results")
runs = ["resnet_head", "resnet_full", "vit_head", "vit_full", "vit_jitter"]
rows = list(csv.DictReader(open(r / "predictions.csv")))
pred = np.array([[x["predicted"] for x in rows if x["run"] == n] for n in runs])
truth = np.array([x["true"] for x in rows[:3669]])
hits = pred == truth
print("correct models per image", np.bincount(hits.sum(0)))
print("same wrong", sum((pred == pred[0]).all(0) & ~hits[0]))
for i, j in [(0, 1), (2, 3), (3, 4), (2, 4)]:
    print(
        i, j, sum(pred[i] != pred[j]), sum(hits[i] & ~hits[j]), sum(hits[j] & ~hits[i])
    )
for n in runs:
    m = [x for x in rows if x["run"] == n]
    print(
        n,
        sum(float(x["confidence"]) >= 0.9 and x["true"] != x["predicted"] for x in m),
        sum(float(x["confidence"]) >= 0.9 for x in m),
        sum(x["true"] in [x["predicted"], x["top2"], x["top3"]] for x in m),
    )
fig, axs = plt.subplots(1, 2, figsize=(11, 4.9))
labels = [
    "Birman",
    "Ragdoll",
    "Siamese",
    "Bengal",
    "Egyptian Mau",
    "American Pit Bull Terrier",
    "Staffordshire Bull Terrier",
]
for ax, k in zip(axs, [2, 3]):
    mat = np.array(
        [[sum((truth == i) & (pred[k] == j)) for j in labels] for i in labels]
    )
    mat = np.c_[mat, [sum(truth == i) - sum(x) for i, x in zip(labels, mat)]]
    print(mat)
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=100)
    short = [
        "Birman",
        "Ragdoll",
        "Siamese",
        "Bengal",
        "Egyptian Mau",
        "Pit bull",
        "Staffordshire",
    ]
    ax.set_xticks(range(8), short + ["Other"], rotation=55, ha="right")
    ax.set_yticks(range(7), short)
    ax.set_title(["Frozen ViT", "Fine-tuned ViT"][k - 2], weight="bold")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            str(v),
            color="white" if v > 60 else "#1b3641",
            ha="center",
            va="center",
        )
fig.tight_layout()
plt.savefig("report/confusion.pdf", bbox_inches="tight")
