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
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED + epoch),
    )


def step(m, batches, opt=None):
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
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=amp()):
                z = m(x)
            loss = nn.functional.cross_entropy(z.float(), y)
            if opt:
                loss.backward()
                opt.step()
        total += loss.item() * len(y)
        pred.append(z.detach().float().cpu())
        labels.append(y.cpu())
        if i % 40 == 0:
            print(i, len(batches), round(time.time() - start, 1), flush=True)
    y = torch.cat(labels)
    z = torch.cat(pred)
    return (
        dict(loss=total / len(y), acc=(z.argmax(1) == y).double().mean().item()),
        z,
        y,
    )


def amp():
    return (
        torch.cuda.is_bf16_supported()
        if DEVICE == "cuda"
        else hasattr(torch.cpu, "_is_avx512_bf16_supported")
        and torch.cpu._is_avx512_bf16_supported()
    )


def train(run, a, info, out, epochs):
    path = out / run
    path.mkdir(exist_ok=True)
    frozen = run.endswith("head")
    lr = 0.003 if run.startswith("resnet") else 0.001
    body_lr = 0.0001 if run.startswith("resnet") else 0.00001
    torch.manual_seed(SEED)
    m = model(run)
    m[0].requires_grad_(not frozen)
    groups = [dict(params=m[1].parameters(), lr=lr)]
    if not frozen:
        groups.append(dict(params=m[0].parameters(), lr=body_lr))
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    history = []
    if (path / "last.pt").exists():
        state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
        del state
    for epoch in range(len(history) + 1, epochs + 1):
        print(run, epoch, flush=True)
        torch.manual_seed(SEED + epoch)
        tr = step(m, loader(a, info["train"], epoch, run == "vit_jitter"), opt)[0]
        va = step(m, loader(a, info["val"]))[0]
        row = dict(
            epoch=epoch, train=tr, val=va, lr=lr, body_lr=0 if frozen else body_lr
        )
        print(row, flush=True)
        if va["acc"] > max((h["val"]["acc"] for h in history), default=-1):
            torch.save(m.state_dict(), path / "best.tmp")
            (path / "best.tmp").replace(path / "best.pt")
        history.append(row)
        torch.save(
            dict(model=m.state_dict(), opt=opt.state_dict(), history=history),
            path / "tmp",
        )
        (path / "tmp").replace(path / "last.pt")
        (path / "history.json").write_text(json.dumps(history, indent=2))
    (path / "last.pt").unlink(missing_ok=True)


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


if __name__ == "__main__":
    start = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", choices=RUNS, default=RUNS)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--phase", choices=["train", "test", "both"], default="both")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    a, b, info = data(args.out)
    print(DEVICE, amp(), len(info["train"]), len(info["val"]), len(b), flush=True)
    if args.phase != "test":
        for run in args.runs:
            hist = args.out / run / "history.json"
            if hist.exists() and len(json.loads(hist.read_text())) == args.epochs:
                continue
            train(run, a, info, args.out, args.epochs)
    if args.phase != "train":
        for run in args.runs:
            if not (args.out / run / "metrics.json").exists():
                test(run, b, info, args.out)
