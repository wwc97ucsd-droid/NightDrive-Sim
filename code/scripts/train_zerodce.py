import os
import sys
import json
import argparse
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods.zerodce import DCENet, apply_curves, spatial_consistency, exposure_loss, color_loss, tv_loss  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")


class NightCrops(Dataset):
    def __init__(self, size=224):
        self.size = size
        with open(os.path.join(DATA, "train", "labels.json")) as f:
            recs = json.load(f)
        self.recs = [r for r in recs if r["illum"] <= 3.0]
        self.root = os.path.join(DATA, "train", "images")

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        im = cv2.imread(os.path.join(self.root, r["name"]))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.random.randint(0, im.shape[1] - self.size)
        y = np.random.randint(0, im.shape[0] - self.size)
        im = im[y:y + self.size, x:x + self.size]
        if np.random.rand() < 0.5:
            im = im[:, ::-1]
        return torch.from_numpy(im.transpose(2, 0, 1).copy()).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    dev = "cuda"
    ds = NightCrops()
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    net = DCENet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    outdir = os.path.join(ROOT, "data", "models")
    os.makedirs(outdir, exist_ok=True)
    for ep in range(args.epochs):
        net.train()
        run = 0
        for x in dl:
            x = x.to(dev)
            A = net(x)
            y = apply_curves(x, A, 8)
            loss = (1.0 * spatial_consistency(y, x) + 10.0 * exposure_loss(y) +
                    5.0 * color_loss(y) + 200.0 * tv_loss(A, x))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss.detach())
        sched.step()
        print(f"ep {ep:02d} loss {run/len(dl):.4f}", flush=True)
        torch.save(net.state_dict(), os.path.join(outdir, "zerodce.pt"))
    print("done")


if __name__ == "__main__":
    main()
