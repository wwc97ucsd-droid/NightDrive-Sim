import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import torchvision.transforms.functional as TF

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CLS_ID = {"car": 0, "pedestrian": 1, "sign": 2}


class NDSDataset(Dataset):
    def __init__(self, root, split, train=False, min_illum=0.0):
        self.root = root
        self.split = split
        self.train = train
        with open(os.path.join(root, split, "labels.json")) as f:
            self.records = json.load(f)
        if min_illum > 0:
            self.records = [r for r in self.records if r["illum"] >= min_illum]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = cv2.imread(os.path.join(self.root, self.split, "images", r["name"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        boxes = np.array([[b["x0"], b["y0"], b["x1"], b["y1"]] for b in r["boxes"]], np.float32)
        classes = np.array([CLS_ID[b["cls"]] for b in r["boxes"]], np.int64)
        if self.train:
            img = self._augment(img)
            if np.random.rand() < 0.5:
                img = img[:, ::-1].copy()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        x = (img - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1)).float()
        return x, torch.from_numpy(boxes), torch.from_numpy(classes), r["name"]

    def _augment(self, img):
        rng = np.random
        # gamma / brightness / contrast jitter
        g = np.exp(rng.uniform(-0.30, 0.25))
        img = np.power(np.clip(img, 0, 1), g)
        img = np.clip(img * rng.uniform(0.80, 1.20) + rng.uniform(-0.04, 0.04), 0, 1)
        # sensor noise
        if rng.rand() < 0.5:
            img = np.clip(img + rng.normal(0, rng.uniform(0.005, 0.03), img.shape), 0, 1)
        # channel jitter
        img = np.clip(img * rng.uniform(0.95, 1.05, (1, 1, 3)), 0, 1)
        return img.astype(np.float32)
