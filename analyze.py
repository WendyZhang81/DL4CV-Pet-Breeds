"""Paired evaluation from saved test logits. No training or inference."""

import csv, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from train import RUNS

names = ["ResNet head", "ResNet full", "ViT head", "ViT full", "ViT jitter"]
colors = ["#78a3ca", "#163e65", "#edb77b", "#b45323", "#08776b"]
root = Path("results")


def read(path):
    return json.loads(path.read_text())


def save(name):
    plt.savefig(root / (name + ".png"), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close()


def table(name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        csv.writer(f).writerows(rows)


def paired(a, b):
    d = b.astype(float) - a
    rng = np.random.default_rng(42)
    counts = np.bincount(d.astype(int) + 1, minlength=3)
    samples = rng.multinomial(len(d), counts / len(d), size=10000)
    lo, hi = np.percentile((samples[:, 2] - samples[:, 0]) * 100 / len(d), [2.5, 97.5])
    return [counts[2], counts[0], round(d.mean() * 100, 3), round(lo, 3), round(hi, 3)]


def main():
    info = read(root / "split.json")
    breeds = info["classes"]
    files = info["test_files"]
    summary = [
        ["run", "epoch", "val_pct", "correct", "test_pct", "macro_recall_pct", "loss"]
    ]
    rows = [["run", "file", "true", "predicted", "confidence", "top2", "top3"]]
    hits = []
    probs = []
    preds = []
    hist = []
    pairs = [["run", "breed_a", "breed_b", "a_to_b", "b_to_a"]]
    for run in RUNS:
        folder = root / run
        h = read(folder / "history.json")
        hist.append(h)
        best = max(h, key=lambda r: r["val"]["acc"])
        t = torch.load(folder / "test.pt", weights_only=True)
        p = t["logits"].softmax(1).numpy()
        y = t["labels"].numpy()
        assert len(y) == len(files) and np.isfinite(p).all()
        if hits:
            assert np.array_equal(truth, y)
        truth = y
        ranks = np.argsort(-p, axis=1, kind="stable")
        pred = ranks[:, 0]
        hit = pred == y
        assert abs(hit.mean() - read(folder / "metrics.json")["acc"]) < 1e-6
        hits.append(hit)
        probs.append(p)
        preds.append(pred)
        for i, (r, c) in enumerate(zip(ranks, y)):
            rows.append(
                [
                    run,
                    files[i],
                    breeds[c],
                    breeds[r[0]],
                    p[i, r[0]],
                    breeds[r[1]],
                    breeds[r[2]],
                ]
            )
        cm = np.bincount(37 * y + pred, minlength=37**2).reshape(37, 37)
        summary.append(
            [
                run,
                best["epoch"],
                round(100 * best["val"]["acc"], 2),
                hit.sum(),
                round(100 * hit.mean(), 2),
                round(100 * np.mean(cm.diagonal() / cm.sum(1)), 2),
                round(read(folder / "metrics.json")["loss"], 4),
            ]
        )
        table(
            run + "_matrix",
            [["truth"] + breeds] + [[b, *r] for b, r in zip(breeds, cm)],
        )
        for i, j in sorted(
            zip(*np.triu_indices(37, 1)), key=lambda ij: -(cm + cm.T)[ij]
        )[:10]:
            pairs.append([run, breeds[i], breeds[j], cm[i, j], cm[j, i]])
        fig, ax = plt.subplots(figsize=(10, 9))
        mat = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set(
            xticks=range(37), yticks=range(37), xlabel="Prediction", ylabel="True breed"
        )
        ax.set_xticklabels(breeds, rotation=90, fontsize=8)
        ax.set_yticklabels(breeds, fontsize=8)
        fig.colorbar(mat, ax=ax, shrink=0.75, label="Fraction of true breed")
        save(run + "_matrix")
    table("summary", summary)
    table("predictions", rows)
    table("pairs", pairs)
    table(
        "recall",
        [["breed", "n"] + RUNS]
        + [
            [b, int(sum(y == i)), *[round(h[y == i].mean() * 100, 2) for h in hits]]
            for i, b in enumerate(breeds)
        ],
    )
    table(
        "effects",
        [["from", "to", "fixed", "lost", "delta_pp", "low", "high"]]
        + [
            [RUNS[i], RUNS[j], *paired(hits[i], hits[j])]
            for i, j in [(0, 1), (2, 3), (3, 4), (0, 2), (1, 3)]
        ],
    )
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric in zip(axs, ["acc", "loss"]):
        for h, n, c in zip(hist, names, colors):
            for split, style in [("train", "--"), ("val", "-")]:
                ax.plot(
                    [r["epoch"] for r in h],
                    [r[split][metric] for r in h],
                    style,
                    marker="o",
                    color=c,
                    label=n if split == "val" else None,
                )
        ax.set(
            xticks=range(1, 1 + max(map(len, hist))),
            xlabel="Epoch",
            ylabel="Accuracy" if metric == "acc" else "Cross-entropy",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save("curves")
    for k, run in enumerate(RUNS):
        conf = probs[k].max(1)
        fig, axs = plt.subplots(2, 3, figsize=(8, 5.6))
        for row, mask in enumerate([hits[k], ~hits[k]]):
            ids = np.flatnonzero(mask)
            order = ids[np.argsort(-conf[ids])]
            if row == 0:
                order = order[len(order) // 2 :]
            for ax, i in zip(axs[row], order[:3]):
                im = Image.open(Path("data/oxford-iiit-pet/images") / files[i]).convert(
                    "RGB"
                )
                from torchvision.transforms import functional as F

                ax.imshow(F.center_crop(F.resize(im, 256), 224))
                ax.axis("off")
                ax.set_title(
                    f"{breeds[y[i]]}\n{breeds[preds[k][i]]} ({conf[i]:.1%})",
                    fontsize=10,
                )
                print(
                    run, files[i], breeds[y[i]], breeds[preds[k][i]], round(conf[i], 3)
                )
        fig.tight_layout()
        save(run + "_examples")


if __name__ == "__main__":
    main()
