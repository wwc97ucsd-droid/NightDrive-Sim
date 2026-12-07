import os
import sys
import time
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detection.model import CenterNet, focal_loss, reg_l1, encode  # noqa: E402
from detection.data import NDSDataset  # noqa: E402
from detection.metrics import decode, evaluate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "nds")


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    boxes = [b[1] for b in batch]
    classes = [b[2] for b in batch]
    names = [b[3] for b in batch]
    return xs, boxes, classes, names


@torch.no_grad()
def validate(model, loader, device, n_classes=3):
    model.eval()
    preds, gts = [], []
    for x, boxes, classes, _ in loader:
        x = x.to(device)
        hm, wh, off = model(x)
        for i in range(x.shape[0]):
            pb, ps, pc = decode(hm[i:i + 1].cpu(), wh[i:i + 1].cpu(), off[i:i + 1].cpu())
            preds.append((pb, ps, pc))
            gts.append((boxes[i].numpy(), classes[i].numpy()))
    return evaluate(preds, gts, n_classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", type=str, default=os.path.join(ROOT, "data", "models"))
    ap.add_argument("--min-illum", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="detector")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr = NDSDataset(DATA, "train", train=True, min_illum=args.min_illum)
    va = NDSDataset(DATA, "val", train=False, min_illum=args.min_illum)
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=4,
                    collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(va, batch_size=8, shuffle=False, num_workers=2, collate_fn=collate)
    print(f"train {len(tr)}  val {len(va)}  device {device}", flush=True)

    model = CenterNet(pretrained=True).to(device)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(len(tl), 1), pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best = -1.0
    log = []
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        run = 0.0
        for it, (x, boxes, classes, _) in enumerate(tl):
            x = x.to(device, non_blocking=True)
            hms, whs, offs, masks = [], [], [], []
            for b, c in zip(boxes, classes):
                hm, wh, off, m = encode(b, c, 64, 96)
                hms.append(hm); whs.append(wh); offs.append(off); masks.append(m)
            hm = torch.stack(hms).to(device)
            wh = torch.stack(whs).to(device)
            off = torch.stack(offs).to(device)
            mask = torch.stack(masks).to(device)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                ph, pw, po = model(x)
                loss = focal_loss(ph, hm) + 0.1 * reg_l1(pw, wh, mask) + 1.0 * reg_l1(po, off, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += float(loss.detach())
            if it % 50 == 0:
                print(f"ep {ep:02d} it {it:03d} loss {float(loss):.3f}", flush=True)
        m = validate(model, vl, device)
        rec = dict(epoch=ep, loss=run / max(len(tl), 1), **m, time=time.time() - t0)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if m["mAP"] > best:
            best = m["mAP"]
            torch.save(model.state_dict(), os.path.join(args.out, f"{args.tag}_best.pt"))
        torch.save(model.state_dict(), os.path.join(args.out, f"{args.tag}_last.pt"))
        with open(os.path.join(args.out, f"{args.tag}_log.json"), "w") as f:
            json.dump(log, f, indent=2)
    print("best mAP", best)


if __name__ == "__main__":
    main()
