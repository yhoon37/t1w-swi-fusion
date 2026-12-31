"""Write a small synthetic T1w-SWI slice set for checking that training runs.

The images are ellipses with noise. They are not MRI, contain no patient data, and
cannot be used to reproduce the thesis results.
"""
import argparse
import csv
import os

import numpy as np


def ellipse(shape, cy, cx, ry, rx):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1


def make_pair(rng, size=192):
    s = (size, size)
    cy, cx = size / 2 + rng.uniform(-4, 4, 2)
    ry, rx = rng.uniform(78, 86), rng.uniform(62, 70)
    brain = ellipse(s, cy, cx, ry, rx)
    white = ellipse(s, cy, cx, ry - 14, rx - 14)
    t1w, swi = np.zeros(s), np.zeros(s)
    t1w[brain], t1w[white] = 0.5, 0.85
    swi[brain], swi[white] = 0.75, 0.7
    for side in (-1, 1):
        outer = ellipse(s, cy, cx + side * 26, 20, 8)      # putamen-like
        inner = ellipse(s, cy + 2, cx + side * 16, 12, 5)  # pallidum-like
        t1w[outer], t1w[inner] = 0.65, 0.75
        swi[outer], swi[inner] = rng.uniform(0.3, 0.5), rng.uniform(0.15, 0.3)
    out = []
    for img in (t1w, swi):
        img = img + rng.normal(0, 0.02, s) * brain
        out.append(np.clip(img, 0, 1).astype(np.float32))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--val", type=int, default=8)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "slices.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t1", "swi", "split"])
        for split, count in (("train", args.train), ("val", args.val)):
            for i in range(count):
                names = [f"{split}_{i:03d}_{m}.npy" for m in ("t1", "swi")]
                for name, img in zip(names, make_pair(rng)):
                    np.save(os.path.join(args.out, name), img)
                writer.writerow([*names, split])


if __name__ == "__main__":
    main()
