"""Paired T1w-SWI axial slices listed in a CSV file with columns: t1, swi, split."""
import os
import random

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def augment(img, mode):
    """One of 8 flips / 90-degree rotations (the scheme used by SwinIR and KAIR)."""
    if mode == 0:
        return img
    if mode == 1:
        return np.flipud(np.rot90(img))
    if mode == 2:
        return np.flipud(img)
    if mode == 3:
        return np.rot90(img, k=3)
    if mode == 4:
        return np.flipud(np.rot90(img, k=2))
    if mode == 5:
        return np.rot90(img)
    if mode == 6:
        return np.rot90(img, k=2)
    return np.flipud(np.rot90(img, k=3))


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0)


class T1wSWISlices(Dataset):
    """Training returns a random augmented patch; validation returns the full slice."""

    def __init__(self, frame, root, patch_size, training):
        self.frame = frame
        self.root = root
        self.patch_size = patch_size
        self.training = training
        self.cache = {}

    def __len__(self):
        return len(self.frame)

    def _load(self, index):
        if index not in self.cache:
            row = self.frame.iloc[index]
            self.cache[index] = tuple(
                np.load(os.path.join(self.root, row[key])).astype(np.float32) for key in ("t1", "swi")
            )
        return self.cache[index]

    def __getitem__(self, index):
        t1w, swi = self._load(index)
        if self.training:
            p = self.patch_size
            h, w = t1w.shape
            top, left = random.randint(0, max(0, h - p)), random.randint(0, max(0, w - p))
            mode = random.randint(0, 7)
            t1w, swi = (augment(x[top:top + p, left:left + p], mode) for x in (t1w, swi))
        return {"t1w": to_tensor(t1w), "swi": to_tensor(swi)}


class SliceDataModule(pl.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage=None):
        # Relative slice paths are resolved against the folder that holds the CSV.
        root = os.path.dirname(os.path.abspath(self.cfg.csv))
        frame = pd.read_csv(self.cfg.csv)
        splits = {s: frame[frame["split"] == s].reset_index(drop=True) for s in ("train", "val")}
        self.train_set = T1wSWISlices(splits["train"], root, self.cfg.patch_size, training=True)
        self.val_set = T1wSWISlices(splits["val"], root, self.cfg.patch_size, training=False)

    def _loader(self, dataset, training):
        workers = self.cfg.num_workers
        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size if training else self.cfg.val_batch_size,
            shuffle=training,
            drop_last=training,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self):
        return self._loader(self.train_set, True)

    def val_dataloader(self):
        return self._loader(self.val_set, False)
