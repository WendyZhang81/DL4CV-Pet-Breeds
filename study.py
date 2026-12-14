"""Validation sweep with resumable trials and a locked final evaluation."""

import csv, json, random, shutil, os, argparse
from pathlib import Path
import numpy as np
import torch
import train as t

HEAD = {"resnet": [0.001, 0.003], "vit": [0.0003, 0.001]}
BODY = {"resnet": [0.00003, 0.0001], "vit": [0.000003, 0.00001]}
MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 5, 8, 2


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def save(path, obj):
    tmp = path.with_suffix(".saving")
    torch.save(obj, tmp)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def best(history):
    return max(history, key=lambda row: row["val"]["acc"])


def finished(h):
    return len(h) >= MAX_EPOCHS or (
        len(h) >= MIN_EPOCHS and len(h) - best(h)["epoch"] >= PATIENCE
    )


def fit(run, ds, info, folder, lr, body):
    folder.mkdir(exist_ok=True, parents=True)
    config = dict(
        run=run,
        lr=lr,
        body_lr=body,
        seed=t.SEED,
        minimum=MIN_EPOCHS,
        maximum=MAX_EPOCHS,
        patience=PATIENCE,
    )
    if (folder / "config.json").exists():
        if read(folder / "config.json") != config:
            raise RuntimeError("Use a new directory for changed settings")
    else:
        write(folder / "config.json", config)
    if (folder / "done.json").exists() and (folder / "best.pt").exists():
        return read(folder / "done.json")
    print("Starting", config, flush=True)
    torch.manual_seed(t.SEED)
    m = t.model(run)
    m[0].requires_grad_(bool(body))
    groups = [dict(params=m[1].parameters(), lr=lr)]
    if body:
        groups.append(dict(params=m[0].parameters(), lr=body))
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=t.DEVICE == "cuda" and not t.BF16)
    h = []
    last = folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        h = state["history"]
        del state
    while not finished(h):
        epoch = len(h) + 1
        torch.manual_seed(t.SEED + epoch)
        tr = t.step(
            m, t.loader(ds, info["train"], epoch, run == "vit_jitter"), opt, scaler
        )[0]
        va = t.step(m, t.loader(ds, info["val"]))[0]
        row = dict(epoch=epoch, train=tr, val=va, lr=lr, body_lr=body)
        print(run, row, flush=True)
        if not h or va["acc"] > best(h)["val"]["acc"]:
            save(folder / "best.pt", m.state_dict())
        h.append(row)
        save(
            last,
            dict(
                model=m.state_dict(),
                opt=opt.state_dict(),
                history=h,
                scaler=scaler.state_dict(),
            ),
        )
        write(folder / "history.json", h)
    write(folder / "history.json", h)
    winner = best(h)
    result = dict(
        run=run,
        lr=lr,
        body_lr=body,
        epochs=len(h),
        best_epoch=winner["epoch"],
        val_accuracy=winner["val"]["acc"],
        val_loss=winner["val"]["loss"],
        trial=folder.name,
    )
    write(folder / "done.json", result)
    last.unlink(missing_ok=True)
    return result


def search(ds, info, root):
    rows = []
    chosen = {}
    for run in t.RUNS:
        arch = run.split("_")[0]
        if run.endswith("_head"):
            candidates = [(lr, 0) for lr in HEAD[arch]]
        elif run.endswith("_full"):
            candidates = [(chosen[arch + "_head"]["lr"], b) for b in BODY[arch]]
        else:
            candidates = [(chosen["vit_full"]["lr"], chosen["vit_full"]["body_lr"])]
        pool = []
        for i, (lr, b) in enumerate(candidates):
            folder = root / "trials" / f"{run}_{i}"
            r = fit(run, ds, info, folder, lr, b)
            pool.append(r)
            rows.append(r)
        pick = max(pool, key=lambda r: r["val_accuracy"])
        chosen[run] = pick
        dest = root / run
        dest.mkdir(exist_ok=True)
        src = root / "trials" / pick["trial"]
        for file in ["history.json", "best.pt"]:
            shutil.copyfile(src / file, dest / file)
    with (root / "lr_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*rows[0], "selected"])
        w.writeheader()
        for row in rows:
            w.writerow(dict(row, selected=row == chosen[row["run"]]))
    write(root / "selection.json", chosen)
    print("Locked validation selections", chosen, flush=True)


def evaluate(ds, info, root):
    chosen = read(root / "selection.json")
    assert set(chosen) == set(t.RUNS)
    for run in t.RUNS:
        path = root / run
        assert best(read(path / "history.json"))["epoch"] == chosen[run]["best_epoch"]
        if (path / "metrics.json").exists() and (path / "test.pt").exists():
            continue
        t.test(run, ds, info, root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["train", "test", "both"])
    args = p.parse_args()
    if t.DEVICE != "cuda":
        raise SystemExit("Select a GPU runtime before starting the full study.")
    root = Path("results")
    root.mkdir(exist_ok=True)
    if (root / "split.json").exists() and not (root / "study.json").exists():
        raise RuntimeError("Baseline results detected. Start in a clean folder.")
    config = dict(
        version=2,
        head=HEAD,
        body=BODY,
        seed=t.SEED,
        min_epochs=MIN_EPOCHS,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
    )
    if (root / "study.json").exists() and read(root / "study.json") != config:
        raise RuntimeError("Settings changed")
    write(root / "study.json", config)
    random.seed(t.SEED)
    np.random.seed(t.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    import torchvision

    meta = dict(
        gpu=torch.cuda.get_device_name(),
        precision=str(t.DTYPE),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
    )
    print(meta, flush=True)
    with (root / "devices.jsonl").open("a") as log:
        print(json.dumps(meta), file=log)
    a, b, info = t.data(root)
    assert [len(info[k]) for k in ["train", "val", "test"]] == [2944, 736, 3669]
    if args.phase != "test" and not (root / "selection.json").exists():
        search(a, info, root)
    if args.phase != "train":
        evaluate(b, info, root)
