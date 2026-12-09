import numpy as np


def map_at_3(scores: np.ndarray, labels: np.ndarray) -> float:
    """MAP@3: 1 if the true class is guess #1, 1/2 if guess #2, 1/3 if guess #3, else 0."""
    top3 = np.argsort(-scores, axis=1)[:, :3]  # the 3 highest-scoring classes per drawing
    points = np.zeros(len(labels))
    for rank in range(3):
        points[top3[:, rank] == labels] = 1 / (rank + 1)
    return float(points.mean())
