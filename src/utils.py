import json
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

def map_at_3(scores: np.ndarray, labels: np.ndarray) -> float:
    """MAP@3: 1 if the true class is guess #1, 1/2 if guess #2, 1/3 if guess #3, else 0."""
    top3 = np.argsort(-scores, axis=1)[:, :3]  # the 3 highest-scoring classes per drawing
    points = np.zeros(len(labels))
    for rank in range(3):
        points[top3[:, rank] == labels] = 1 / (rank + 1)
    return float(points.mean())

def drawing_to_feature_map(drawing, max_length = 200):
    x_values, y_values = [], []
    
    for xs, ys in drawing:
        x_values.extend(xs)
        y_values.extend(ys)
        
    if not x_values:
        return np.zeros((1, 3))
    
    x_values = np.asarray(x_values, dtype = np.float32)
    y_values = np.asarray(y_values, dtype = np.float32)
    x_center = (x_values.min() + x_values.max()) / 2.0
    y_center = (y_values.min() + y_values.max()) / 2.0
    scale = max(x_values.max() - x_values.min(), y_values.max() - y_values.min(), 1.0)
    x_values = (x_values - x_center) / scale
    y_values = (y_values - y_center) / scale
    feature_map = []
    i = 0
    
    for xs, ys in drawing:
        for j in range(len(xs)):
            curr_x = x_values[i]
            curr_y = y_values[i]
            
            if j == 0: # Preserve position of first point in a stroke
                dx, dy = curr_x, curr_y
            else: # Get movement for all other points in a stroke
                dx = curr_x - x_values[i - 1]
                dy = curr_y - y_values[i - 1]
                
            is_pen_down = float(j == len(xs) - 1)
            feature_map.append([dx, dy, is_pen_down])
            i += 1
    feature_map = np.asarray(feature_map, dtype = np.float32)
    if len(feature_map) > max_length:
        feature_map = feature_map[:max_length].copy()
        feature_map[-1, 2] = 1.0 # Cut off feature map early
    return feature_map

def pad_longest_sequence(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(i) for i in sequences], dtype = torch.long)
    sequences = pad_sequence(sequences, batch_first = True, padding_value = 0.0)
    labels = torch.stack(labels)
    return sequences, lengths, labels

class RNNData(Dataset):
    def __init__(self, filepath, classes):
        self.samples = []
        self.labels = []
        label_map = {
            name: i for i, name in enumerate(classes)
        }
        with open(filepath, "r", encoding = "utf-8") as f:
            for line in f:
                record = json.loads(line)
                self.samples.append(drawing_to_feature_map(record["drawing"]))
                self.labels.append(label_map[record["word"]])
        self.labels = np.asarray(self.labels, dtype = np.int64)
    
    def sample(self, per_class, rng):
        retain = []
        for curr_label in np.unique(self.labels):
            positions = np.where(self.labels == curr_label)[0]
            amount = min(per_class, len(positions))
            selection = rng.choice(positions, size = amount, replace = False)
            retain.extend(selection.tolist())
        retain = np.asarray(retain, dtype = np.int64)
        self.samples = [self.samples[i] for i in retain]
        self.labels = self.labels[retain]
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, key):
        return (
            torch.tensor(self.samples[key], dtype = torch.float32),
            torch.tensor(self.labels[key], dtype = torch.long)
        )