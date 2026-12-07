import os
import sys
import numpy as np
import torch
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detection.model import CenterNet  # noqa: E402
from detection.metrics import decode  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_detector(path, device="cuda"):
    model = CenterNet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


@torch.no_grad()
def detect(model, img_u8, device="cuda", thresh=0.05):
    x = img_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].float().to(device)
    hm, wh, off = model(x)
    boxes, scores, classes = decode(hm.cpu(), wh.cpu(), off.cpu(), thresh=thresh)
    return boxes, scores, classes


def load_split(root, split):
    import json
    with open(os.path.join(root, split, "labels.json")) as f:
        return json.load(f)
