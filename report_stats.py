"""Reconstruct the paper's confidence counts and loss decomposition from test logits."""
from pathlib import Path
import torch

runs = ["resnet_head", "resnet_full", "vit_head", "vit_full", "vit_jitter"]
losses, hits, labels = {}, {}, None
for run in runs:
    data = torch.load(Path("results") / run / "test.pt", map_location="cpu", weights_only=True)
    z, y = data["logits"].double(), data["labels"]
    assert labels is None or torch.equal(labels, y)
    labels = y
    ranks = z.argsort(dim=1, descending=True, stable=True)
    hits[run] = ranks[:, 0] == y
    top3 = (ranks[:, :3] == y[:, None]).any(1)
    confident = z.softmax(1).amax(1) >= .9
    losses[run] = torch.nn.functional.cross_entropy(z, y, reduction="none")
    print(run, "top-3 correct", top3.sum().item(), "confident", confident.sum().item(),
          "confident errors", (confident & ~hits[run]).sum().item())
a, b = "vit_full", "vit_jitter"
for old, new in [(True,True),(False,True),(True,False),(False,False)]:
    mask = (hits[a] == old) & (hits[b] == new)
    diff = losses[b] - losses[a]
    print(old, new, mask.sum().item(), "mean losses", losses[a][mask].mean().item(),
          losses[b][mask].mean().item(), "contribution to total mean", diff[mask].sum().item()/len(mask))
