"""Oxford-IIIT Pet transfer experiments. Run from the repository root."""

import argparse, json, random, time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from torchvision.datasets import OxfordIIITPet

RUNS = ["resnet_head", "resnet_full", "vit_head", "vit_full", "vit_jitter"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(min(8, torch.get_num_threads()))
SEED = 42
start = time.time()
BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if BF16 else torch.float16


def model(run, pretrained=True):
    if run.startswith("resnet"):
        m = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        base = m.fc.in_features
        m.fc = nn.Identity()
    else:
        m = models.vit_b_16(
            weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        )
        base = m.heads.head.in_features
        m.heads = nn.Identity()
    torch.manual_seed(SEED)
    return nn.Sequential(m, nn.Linear(base, 37)).to(
        DEVICE, memory_format=torch.channels_last
    )


def data(out):
    a, b = [OxfordIIITPet("data", s, download=True) for s in ("trainval", "test")]
    assert a.classes == b.classes and len(a.classes) == 37
    rng = random.Random(SEED)
    train, val = [], []
    for c in range(37):
        ids = [i for i, y in enumerate(a._labels) if y == c]
        rng.shuffle(ids)
        k = round(0.8 * len(ids))
        train.extend(ids[:k])
        val.extend(ids[k:])
    assert not set(train) & set(val) and len(train) + len(val) == len(a)
    assert not set(a._images) & set(b._images)
    info = dict(
        train=train,
        val=val,
        test=list(range(len(b))),
        classes=a.classes,
        trainval_files=[p.name for p in a._images],
        test_files=[p.name for p in b._images],
    )
    path = out / "split.json"
    if path.exists():
        assert json.loads(path.read_text()) == info
    else:
        path.write_text(json.dumps(info))
    return a, b, info


norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
evaluation = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])


class Views(Dataset):
    def __init__(self, ds, ids, epoch=0, jitter=False):
        self.ds, self.ids, self.epoch, self.jitter = ds, ids, epoch, jitter

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        x, y = self.ds[idx]
        if not self.epoch:
            return evaluation(x), y
        # Independent per-image seeds keep geometry identical across paired runs.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED + self.epoch * 10000 + idx)
            x = T.RandomHorizontalFlip()(T.RandomResizedCrop(224, scale=(0.7, 1.0))(x))
            if self.jitter:
                x = T.ColorJitter(0.1, 0.1, 0.1, 0.02)(x)
        return norm(T.ToTensor()(x)), y


def loader(ds, ids, epoch=0, jitter=False):
    return DataLoader(
        Views(ds, ids, epoch, jitter),
        batch_size=16,
        shuffle=bool(epoch),
        num_workers=2 if DEVICE == "cuda" else 0,
        pin_memory=DEVICE == "cuda",
        generator=torch.Generator().manual_seed(SEED + epoch),
    )


def step(m, batches, opt=None, scaler=None):
    m.train(opt is not None)
    if opt and not next(m[0].parameters()).requires_grad:
        m[0].eval()
    total = 0
    pred, labels = [], []
    for i, (x, y) in enumerate(batches):
        x = x.to(DEVICE, memory_format=torch.channels_last)
        y = y.to(DEVICE)
        if opt:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(opt is not None):
            with torch.autocast(DEVICE, dtype=DTYPE, enabled=amp()):
                z = m(x)
            loss = nn.functional.cross_entropy(z.float(), y)
            if opt:
                if scaler is None:
                    loss.backward()
                    opt.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
        total += loss.item() * len(y)
        pred.append(z.detach().float().cpu())
        labels.append(y.cpu())
        if i % 40 == 0:
            print(i, len(batches), round(time.time() - start, 1), flush=True)
    y = torch.cat(labels)
    z = torch.cat(pred)
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite logits")
    return (
        dict(loss=total / len(y), acc=(z.argmax(1) == y).double().mean().item()),
        z,
        y,
    )


def amp():
    return DEVICE == "cuda"


def test(run, b, info, out):
    path = out / run
    m = model(run, False)
    m.load_state_dict(
        torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    )
    metrics, z, y = step(m, loader(b, info["test"]))
    print(run, metrics, flush=True)
    torch.save(dict(logits=z, labels=y), path / "test.pt")
    (path / "metrics.json").write_text(json.dumps(metrics))
