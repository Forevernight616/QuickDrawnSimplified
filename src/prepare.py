import glob
import json
import os
import random

import cv2
import numpy as np


class DataPreparer:
    def __init__(self, raw_dir="data/raw", out_dir="data/processed",
                 per_class=5000, train_frac=0.7, val_frac=0.1, image_size=64, seed=42):
        self.raw_dir = raw_dir        # where the .ndjson class files are
        self.out_dir = out_dir        # where train/val/test files are written
        self.per_class = per_class    # drawings sampled from each class
        self.train_frac = train_frac  # test gets whatever is left (0.2)
        self.val_frac = val_frac
        self.image_size = image_size  # images are image_size x image_size pixels
        self.rng = random.Random(seed)  # same seed = same result every run
        self.classes = []             # class names; a class's label is its index here

    def read_file(self, path):
        """Step 1: read one class file. Each line is one drawing (a dictionary)."""
        with open(path) as f:
            return [json.loads(line) for line in f]

    def remove_unrecognized(self, drawings):
        """Step 2: keep only drawings the game recognized."""
        return [d for d in drawings if d["recognized"]]

    def pick_random(self, drawings):
        """Step 3: pick per_class drawings at random (they come back in random order)."""
        return self.rng.sample(drawings, min(len(drawings), self.per_class))

    def split(self, drawings):
        """Step 4: cut one class into train/val/test, i set the default as (70 / 10 / 20)."""
        n_train = int(len(drawings) * self.train_frac)
        n_val = int(len(drawings) * self.val_frac)
        train = drawings[:n_train]
        val = drawings[n_train:n_train + n_val]
        test = drawings[n_train + n_val:]
        return train, val, test

    def save(self, drawings, filename):
        """Step 5: write drawings to out_dir, one per line (same format as the raw files)."""
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, filename), "w") as f:
            for d in drawings:
                f.write(json.dumps(d) + "\n")

    def normalize(self, drawing):
        """Step 6: divide every x and y by 255 so they are between 0 and 1."""
        return [(np.array(xs) / 255.0, np.array(ys) / 255.0) for xs, ys in drawing]

    def rasterize(self, strokes):
        """Step 7: draw the strokes as white lines on a black image."""
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        for xs, ys in strokes:
            # 0-1 coordinates -> pixel positions 0 .. image_size-1
            points = np.stack([xs, ys], axis=1) * (self.image_size - 1)
            points = points.round().astype(np.int32)
            cv2.polylines(img, [points], isClosed=False, color=255, thickness=2)
        return img

    def save_images(self, drawings, filename):
        """Step 8: normalize + rasterize every drawing, save images (X) and labels (y)."""
        X = np.array([self.rasterize(self.normalize(d["drawing"])) for d in drawings])
        y = np.array([self.classes.index(d["word"]) for d in drawings])
        np.savez_compressed(os.path.join(self.out_dir, filename),
                            X=X, y=y, classes=np.array(self.classes))

    def run(self):
        train_data, val_data, test_data = [], [], []
        # for every class file
        for path in sorted(glob.glob(os.path.join(self.raw_dir, "*.ndjson"))):
            drawings = self.read_file(path)
            drawings = self.remove_unrecognized(drawings)
            if not drawings:
                continue
            drawings = self.pick_random(drawings)
            self.classes.append(drawings[0]["word"])
            tr, va, te = self.split(drawings)
            train_data += tr
            val_data += va
            test_data += te
            print(f"{drawings[0]['word']}: {len(tr)} train, {len(va)} val, {len(te)} test")

        # Mix the classes together so files aren't sorted by class.
        for part in (train_data, val_data, test_data):
            self.rng.shuffle(part)

        self.save(train_data, "train.ndjson")
        self.save(val_data, "val.ndjson")
        self.save(test_data, "test.ndjson")

        self.save_images(train_data, "train_images.npz")
        self.save_images(val_data, "val_images.npz")
        self.save_images(test_data, "test_images.npz")
        print(f"Total: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")


if __name__ == "__main__":
    DataPreparer().run()