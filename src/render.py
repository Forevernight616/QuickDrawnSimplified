import json
import os

import cv2
import numpy as np


class Renderer:
    def __init__(self, processed_dir="data/processed", image_size=64, last_stroke=0.3):
        self.processed_dir = processed_dir  # where prepare.py wrote train/val/test
        self.image_size = image_size  # same as prepare.py
        self.last_stroke = last_stroke  # brightness mode: last stroke 30%, first 100%

        # Use the class list from prepare.py so the labels match the SVM's.
        self.classes = list(
            np.load(os.path.join(processed_dir, "train_images.npz"))["classes"]
        )

    def to_pixels(self, xs, ys):
        """Stroke coordinates (0-255) -> pixel positions (0-63). Same as prepare.py."""
        points = np.stack([np.array(xs) / 255, np.array(ys) / 255], axis=1) * (
            self.image_size - 1
        )
        return points.round().astype(np.int32)

    def render_regular(self, drawing):
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        for xs, ys in drawing:
            cv2.polylines(
                img, [self.to_pixels(xs, ys)], isClosed=False, color=255, thickness=2
            )
        return img

    def brightness(self, i, n_strokes):
        """Brightness (0-255) of stroke number i (0 = first) out of n_strokes."""
        if n_strokes == 1:
            return 255
        frac = 1.0 - (1.0 - self.last_stroke) * i / (n_strokes - 1)
        return int(round(255 * frac))

    def render_brightness(self, drawing):
        """same as regular, but earlier strokes brighter, later strokes dimmer."""
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        n = len(drawing)

        # Draw the last stroke first, so earlier (brighter) strokes end up on top.
        for i in reversed(range(n)):
            xs, ys = drawing[i]
            cv2.polylines(
                img,
                [self.to_pixels(xs, ys)],
                isClosed=False,
                color=self.brightness(i, n),
                thickness=2,
            )
        return img

    def run(self, mode):
        """Render train/val/test with mode "regular" or "brightness" and save them."""
        
        render = {"regular": self.render_regular, "brightness": self.render_brightness}[
            mode
        ]
        for split in ["train", "val", "test"]:
            X, y = [], []
            with open(os.path.join(self.processed_dir, f"{split}.ndjson")) as f:
                for line in f:
                    d = json.loads(line)
                    X.append(render(d["drawing"]))
                    y.append(self.classes.index(d["word"]))
            out = os.path.join(self.processed_dir, f"{split}_images_{mode}.npz")
            np.savez_compressed(
                out, X=np.array(X), y=np.array(y), classes=np.array(self.classes)
            )
            print(split, len(X), "images ->", out)
