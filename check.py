"""Verify split integrity, paired augmentation and frozen BatchNorm behavior."""

import tempfile
from pathlib import Path
import torch
from train import data, Views, model, step, DEVICE
import train

with tempfile.TemporaryDirectory() as path:
    a, b, ids = data(Path(path))
    assert [len(ids[k]) for k in ("train", "val", "test")] == [2944, 736, 3669]
    assert set(ids["train"]) | set(ids["val"]) == set(range(len(a)))
    assert set(a._labels) == set(b._labels) == set(range(37))
    x = Views(a, ids["train"], 1)[0][0]
    assert torch.equal(x, Views(a, ids["train"], 1)[0][0])
    assert not torch.equal(x, Views(a, ids["train"], 1, True)[0][0])
    m = model("resnet_head", False)
    m[0].requires_grad_(False)
    before = m[0].bn1.running_mean.clone()
    head = m[1].weight.detach().clone()
    train.start = train.time.time()
    _, z, _ = step(
        m, [(x[None], torch.tensor([0]))], torch.optim.AdamW(m[1].parameters())
    )
    assert z.shape == (1, 37) and torch.equal(before, m[0].bn1.running_mean)
    assert not torch.equal(head, m[1].weight)
    print("Checks passed on", DEVICE)
