import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class CenterNet(nn.Module):
    """Compact CenterNet with a ResNet-18 encoder and a three-level decoder."""

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)  # /4
        self.layer1 = r.layer1   # 64  /4
        self.layer2 = r.layer2   # 128 /8
        self.layer3 = r.layer3   # 256 /16
        self.layer4 = r.layer4   # 512 /32

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True))
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(True), nn.Conv2d(64, num_classes + 4, 1))
        self.head[-1].bias.data[0:num_classes] = -4.0

    def forward(self, x):
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        u1 = self.up1(c4)
        u1 = u1 + c3
        u2 = self.up2(u1)
        u2 = u2 + c2
        u3 = self.up3(u2)
        u3 = u3 + c1
        out = self.head(u3)
        return out[:, :3], out[:, 3:5], out[:, 5:7]


def focal_loss(pred, gt):
    """Penalty-reduced focal loss (Zhou et al., 2019)."""
    pred = torch.clamp(pred.sigmoid(), 1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = gt.lt(1).float()
    neg_w = torch.pow(1 - gt, 4)
    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_w * neg
    npos = pos.sum()
    if npos == 0:
        return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / npos


def reg_l1(pred, gt, mask):
    mask = mask.unsqueeze(1).repeat(1, pred.shape[1], 1, 1)
    return F.l1_loss(pred * mask, gt * mask, reduction="sum") / (mask.sum() + 1e-4)


def gaussian_radius(h, w, min_overlap=0.7):
    a1 = 1
    b1 = h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 - torch.sqrt(torch.clamp(b1 ** 2 - 4 * a1 * c1, min=0))) / (2 * a1)
    a2 = 4
    b2 = 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 - torch.sqrt(torch.clamp(b2 ** 2 - 4 * a2 * c2, min=0))) / (2 * a2)
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + torch.sqrt(torch.clamp(b3 ** 2 - 4 * a3 * c3, min=0))) / (2 * a3)
    return int(min(abs(r1), abs(r2), abs(r3)))


def draw_gaussian(heatmap, cx, cy, radius):
    d = 2 * radius + 1
    sigma = d / 6.0
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=heatmap.device)
    g = torch.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (2 * sigma * sigma))
    H, W = heatmap.shape
    left, right = min(cx, radius), min(W - cx, radius + 1)
    top, bottom = min(cy, radius), min(H - cy, radius + 1)
    if right + left <= 0 or bottom + top <= 0:
        return
    heatmap[cy - top:cy + bottom, cx - left:cx + right] = torch.maximum(
        heatmap[cy - top:cy + bottom, cx - left:cx + right],
        g[radius - top:radius + bottom, radius - left:radius + right])


def encode(boxes, classes, H, W, stride=4):
    hm = torch.zeros(3, H, W)
    wh = torch.zeros(2, H, W)
    off = torch.zeros(2, H, W)
    mask = torch.zeros(H, W)
    for b, c in zip(boxes, classes):
        cx = (b[0] + b[2]) / 2 / stride
        cy = (b[1] + b[3]) / 2 / stride
        bw = (b[2] - b[0]) / stride
        bh = (b[3] - b[1]) / stride
        ix, iy = int(cx), int(cy)
        if ix < 0 or iy < 0 or ix >= W or iy >= H:
            continue
        r = max(1, gaussian_radius(bh, bw))
        draw_gaussian(hm[c], ix, iy, r)
        wh[0, iy, ix] = bw
        wh[1, iy, ix] = bh
        off[0, iy, ix] = cx - ix
        off[1, iy, ix] = cy - iy
        mask[iy, ix] = 1
    return hm, wh, off, mask
