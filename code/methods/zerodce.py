"""Zero-DCE baseline (Guo et al., CVPR 2020), re-implemented for training on
NightDrive-Sim."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(i, o):
    return nn.Conv2d(i, o, 3, 1, 1)


class DCENet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv(3, 32)
        self.conv2 = conv(32, 32)
        self.conv3 = conv(32, 32)
        self.conv4 = conv(64, 32)
        self.conv5 = conv(64, 32)
        self.conv6 = conv(64, 32)
        self.conv7 = conv(64, 24)
        self.relu = nn.ReLU(True)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(torch.cat([x2, x3], 1)))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.conv6(torch.cat([x4, x5], 1)))
        return torch.tanh(self.conv7(torch.cat([x5, x6], 1)))


def apply_curves(x, A, n_iter=8):
    r = [x]
    for i in range(n_iter):
        a = A[:, 3 * i:3 * i + 3]
        r.append(r[-1] + a * (r[-1] * r[-1] - r[-1]))
    return r[-1]


def spatial_consistency(y, x):
    d = 0
    for i in range(4):
        d = d + torch.mean(torch.abs(
            (y - torch.roll(y, 1, i // 2 + 2)) - (x - torch.roll(x, 1, i // 2 + 2))).pow(2))
    return d / 4


def exposure_loss(y, mean_val=0.45):
    m = F.avg_pool2d(y, 16)
    return torch.mean((m - mean_val).pow(2))


def color_loss(y):
    a, b, c = y[:, 0], y[:, 1], y[:, 2]
    return (torch.mean((a - b).pow(2)) + torch.mean((b - c).pow(2)) +
            torch.mean((a - c).pow(2)))


def tv_loss(A, x):
    gx = torch.mean(torch.abs(A[:, :, :, 1:] - A[:, :, :, :-1]))
    gy = torch.mean(torch.abs(A[:, :, 1:, :] - A[:, :, :-1, :]))
    return gx + gy
