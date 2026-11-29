import json
import os
import time

import numpy as np
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# TODO: move this to utils.py and import it from there, so that it can be used in other models too
def map_at_3(scores: np.ndarray, labels: np.ndarray) -> float:
    """MAP@3: 1 if the true class is guess #1, 1/2 if guess #2, 1/3 if guess #3, else 0."""
    top3 = np.argsort(-scores, axis=1)[:, :3]  # the 3 highest-scoring classes per drawing
    points = np.zeros(len(labels))
    for rank in range(3):
        points[top3[:, rank] == labels] = 1 / (rank + 1)
    return float(points.mean())


class HogSvm:
    def __init__(self, data_dir: str = "data/processed", out_dir: str = "results/svm",
                 per_class: int = 500, c_param: float = 1.0, gamma: float | str = "scale",
                 seed: int = 42) -> None:
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.per_class = per_class
        self.c_param = c_param      # SVM "C": strictness: higher = fewer training mistakes, more overfitting
        self.gamma = gamma          # reach of each drawing: higher = wigglier boundary
        self.rng = np.random.default_rng(seed)
        self.model = SVC(kernel="rbf", C=self.c_param, gamma=self.gamma)


    def load(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Step 1: load one split; scale pixels from 0-255 to 0-1."""
        data = np.load(os.path.join(self.data_dir, f"{split}_images.npz"))
        return data["X"] / 255.0, data["y"]

    def sample(self, images: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step 2: keep {self.per_class} random drawings from each class. SVM is too slow to train on all drawings."""
        keep = []
        for label in np.unique(labels):  # each class: 0, 1, ..., 19
            class_positions = np.where(labels == label)[0]
            how_many = self.per_class
            chosen = self.rng.choice(class_positions, how_many, replace=False)
            keep.extend(chosen)
        return images[keep], labels[keep]


    def hog_features(self, images: np.ndarray) -> np.ndarray:
        """Step 3: turn each 64x64 image into 1,764 HOG numbers."""
        features = []
        for img in images:
            img_features = hog(img,
                            orientations=9,
                            pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2),
                            block_norm="L2-Hys")
            features.append(img_features)
        return np.array(features)

    def score(self, features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        """Score one split: MAP@3 and top-1 accuracy."""
        scores = self.model.decision_function(features)  # one score per class, highest = best
        return {"map3": map_at_3(scores, labels),
                "accuracy": float((scores.argmax(axis=1) == labels).mean())}

    def run(self) -> dict:
        train_images, train_labels = self.load("train")
        val_images, val_labels = self.load("val")
        test_images, test_labels = self.load("test")
        train_images, train_labels = self.sample(train_images, train_labels)

        print("Extracting HOG features...")
        train_feats = self.hog_features(train_images)
        val_feats = self.hog_features(val_images)
        test_feats = self.hog_features(test_images)

        # Step 4: scale each feature. Fit on train only, then apply to val/test.
        scaler = StandardScaler().fit(train_feats)
        train_feats = scaler.transform(train_feats)
        val_feats = scaler.transform(val_feats)
        test_feats = scaler.transform(test_feats)

        # Step 5: train the SVM (scikit-learn builds the 190 one-vs-one SVMs itself).
        print(f"Training on {len(train_labels)} drawings...")
        start = time.time()
        self.model.fit(train_feats, train_labels)
        train_time = time.time() - start

        # Step 6: evaluate.
        results = {"per_class": self.per_class, "C": self.c_param, "gamma": self.gamma,
                   "train_seconds": round(train_time, 1),
                   "train": self.score(train_feats, train_labels),
                   "val": self.score(val_feats, val_labels),
                   "test": self.score(test_feats, test_labels)}
        print(json.dumps(results, indent=2))

        os.makedirs(self.out_dir, exist_ok=True)
        name = f"svm_n{self.per_class}_C{self.c_param}_g{self.gamma}.json"
        with open(os.path.join(self.out_dir, name), "w") as file:
            json.dump(results, file, indent=2)
        return results


if __name__ == "__main__":
    HogSvm(per_class=500, c_param=1.0, gamma="scale").run()