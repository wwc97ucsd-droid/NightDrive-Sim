import numpy as np

try:  # torch is only required for the raw-heatmap decoder, not for the metrics
    import torch
except ImportError:  # pragma: no cover - keeps the metric helpers importable
    torch = None


def iou_matrix(a, b):
    """a: (N,4), b: (M,4) in xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def decode(hm, wh, off, stride=4, topk=100, thresh=0.05):
    """Decode a single image's heads into (boxes, scores, classes)."""
    if torch is None:
        raise ImportError("torch is required to decode raw heatmaps")
    hm = hm.sigmoid()
    keep = torch.nn.functional.max_pool2d(hm, 3, 1, 1)
    hm = hm * (keep == hm).float()
    B, C, H, W = hm.shape
    scores, inds, clses = [], [], []
    for c in range(C):
        s, ind = torch.topk(hm[0, c].flatten(), topk)
        scores.append(s)
        inds.append(ind)
        clses.append(torch.full_like(ind, c))
    scores = torch.cat(scores)
    inds = torch.cat(inds)
    clses = torch.cat(clses)
    ys = (inds // W).float()
    xs = (inds % W).float()
    m = scores > thresh
    scores, ys, xs, clses = scores[m], ys[m], xs[m], clses[m]
    whv = wh[0, :, ys.long(), xs.long()].t()
    offv = off[0, :, ys.long(), xs.long()].t()
    cx = (xs + offv[:, 0]) * stride
    cy = (ys + offv[:, 1]) * stride
    bw = whv[:, 0] * stride
    bh = whv[:, 1] * stride
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return boxes.numpy(), scores.numpy(), clses.numpy()


def average_precision(pred, gt, iou_thr, n_classes=3):
    """COCO-style AP (101-point) for one IoU threshold.
    pred/gt: lists per image of (boxes, scores, classes)."""
    aps = []
    for c in range(n_classes):
        records = []
        npos = 0
        for i, (pb, ps, pc) in enumerate(pred):
            gb, gc = gt[i]
            npos += int((gc == c).sum())
            m = pc == c
            for b, s in zip(pb[m], ps[m]):
                records.append((float(s), i, b))
        if npos == 0:
            aps.append(float("nan"))
            continue
        records.sort(key=lambda r: -r[0])
        used = {i: np.zeros(len(gt[i][0]), bool) for i in range(len(gt))}
        tp, fp = [], []
        for s, i, b in records:
            gb, gc = gt[i]
            mask = gc == c
            ious = iou_matrix(b[None], gb[mask])[0] if mask.sum() else np.zeros(0)
            j = int(np.argmax(ious)) if len(ious) else -1
            if len(ious) and ious[j] >= iou_thr and not used[i][np.where(mask)[0][j]]:
                used[i][np.where(mask)[0][j]] = True
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)
        if not tp:
            aps.append(0.0)
            continue
        tp = np.cumsum(tp)
        fp = np.cumsum(fp)
        rec = tp / npos
        prec = tp / np.maximum(tp + fp, 1e-9)
        # 101-point interpolation
        grid = np.linspace(0, 1, 101)
        p = np.zeros_like(grid)
        for k, g in enumerate(grid):
            mask = rec >= g
            p[k] = prec[mask].max() if mask.any() else 0.0
        aps.append(float(p.mean()))
    return aps


def evaluate(pred, gt, n_classes=3):
    out = {}
    ious = np.arange(0.5, 0.96, 0.05)
    ap = np.array([average_precision(pred, gt, t, n_classes) for t in ious])  # (T,C)
    out["AP50"] = float(np.nanmean(ap[0]))
    out["AP75"] = float(np.nanmean(ap[5]))
    out["mAP"] = float(np.nanmean(ap))
    out["per_class_AP50"] = [float(x) for x in ap[0]]
    # small / medium / large by GT area
    area_gt = [[] for _ in range(3)]
    for i in range(len(gt)):
        gb, _ = gt[i]
        a = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
        area_gt[0].append(a < 1024)
        area_gt[1].append((a >= 1024) & (a < 9216))
        area_gt[2].append(a >= 9216)
    for name, idx in (("APs", 0), ("APm", 1), ("APl", 2)):
        sub_pred, sub_gt = [], []
        for i in range(len(gt)):
            gb, gc = gt[i]
            m = area_gt[idx][i]
            sub_gt.append((gb[m], gc[m]))
            sub_pred.append(pred[i])
        v = average_precision(sub_pred, sub_gt, 0.5, n_classes)
        out[name] = float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")
    return out


def ece(pred, gt, iou_thr=0.5, n_bins=15):
    """Expected calibration error of matched detections (IoU 0.5)."""
    conf, correct = [], []
    for i in range(len(gt)):
        pb, ps, pc = pred[i]
        gb, gc = gt[i]
        used = np.zeros(len(gb), bool)
        order = np.argsort(-ps)
        for k in order:
            mask = gc == pc[k]
            if mask.sum() == 0:
                conf.append(float(ps[k])); correct.append(0.0); continue
            ious = iou_matrix(pb[k][None], gb[mask])[0]
            j = int(np.argmax(ious))
            gj = np.where(mask)[0][j]
            if ious[j] >= iou_thr and not used[gj]:
                used[gj] = True
                conf.append(float(ps[k])); correct.append(1.0)
            else:
                conf.append(float(ps[k])); correct.append(0.0)
    conf = np.array(conf); correct = np.array(correct)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.sum():
            e += m.sum() / len(conf) * abs(correct[m].mean() - conf[m].mean())
    return float(e), conf, correct
