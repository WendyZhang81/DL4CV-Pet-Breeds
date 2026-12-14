"""Predict top three breeds for one photograph with a trained checkpoint."""

import argparse, json
from pathlib import Path
from PIL import Image
import torch
from train import model, evaluation, RUNS, DEVICE, amp


def predict(image, run, root):
    classes = json.loads((root / "split.json").read_text())["classes"]
    m = model(run, False)
    m.load_state_dict(
        torch.load(root / run / "best.pt", map_location="cpu", weights_only=True)
    )
    m.eval()
    x = (
        evaluation(Image.open(image).convert("RGB"))
        .unsqueeze(0)
        .to(DEVICE, memory_format=torch.channels_last)
    )
    with torch.inference_mode(), torch.autocast(
        DEVICE, dtype=torch.bfloat16, enabled=amp()
    ):
        z = m(x)
    scores, indices = z.float().softmax(1)[0].topk(3)
    return [(classes[i], float(s)) for i, s in zip(indices, scores)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--run", choices=RUNS, default="resnet_head")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    print(a.image.name, a.run)
    for name, score in predict(a.image, a.run, a.out):
        print(f"{name:28s} {score:7.2%}")
