import copy
import json
import os
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from render import Renderer
from utils import map_at_3


class CNN(nn.Module):
    """3 rounds of convolution + max-pool, then one final layer.

    Setup:
    32 filters in round 1, 64 in round 2, 128 in round 3.
    Each of the 64 filters in conv2 looks at all 32 images at once and makes 1 new image
    Each of the 128 filters in conv3 looks at all 64 images at once and makes 1 new image

    Each round halves the image size, so 64x64 -> 32x32 -> 16x16 -> 8x8.
    The final layer has one output per class."""

    def __init__(self, num_classes):
        # inheriting from nn.Module is required for PyTorch to know this is a model
        super().__init__()

        # round 1: (1, 64, 64) -> (32, 32, 32)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # round 2: (32, 32, 32) -> (64, 16, 16)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # round 3: (64, 16, 16) -> (128, 8, 8)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool2d(2)

        # final layer: all 128 * 8 * 8 numbers gives one score per class
        self.fc = nn.Linear(128 * 8 * 8, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.flatten(1)  # (N, 128, 8, 8) -> (N, 8192)
        return self.fc(x)  # (N, 8192) -> (N, num_classes)


class CNNTrainer:
    def __init__(
        self,
        mode="regular",
        batch_size=128,
        lr=0.001,
        epochs=15,
        seed=2026,
        processed_dir="data/processed",
        results_dir="results/cnn",
    ):
        self.seed = seed
        self.mode = mode  # "regular" or "brightness"
        self.batch_size = batch_size  # images per batch
        self.lr = lr  # learning rate: how big each weight update is
        self.epochs = epochs  # how many times to go through the training set
        self.processed_dir = processed_dir
        self.results_dir = results_dir
        # use the Mac's GPU if it has one, otherwise the CPU
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

    def load(self, split):
        """Step 1: load the images, labels and class names of one split."""
        path = os.path.join(self.processed_dir, f"{split}_images_{self.mode}.npz")
        # not rendered yet -> render it now
        if not os.path.exists(path):
            Renderer(self.processed_dir).run(self.mode)
        data = np.load(path)
        return data["X"], data["y"], list(data["classes"])

    def make_loader(self, X, y, shuffle):
        """Step 2: wrap images and labels so PyTorch can hand them out in batches."""
        X = torch.from_numpy(X).float() / 255  # normalize pixels to 0-1
        #  (N, 64, 64) -> (N, 1, 64, 64), adding the color channel dimension
        X = X.unsqueeze(1)
        y = torch.from_numpy(y).long()  # labels as integers
        return DataLoader(
            TensorDataset(X, y), batch_size=self.batch_size, shuffle=shuffle
        )

    def train_one_epoch(self, model, loader, optimizer, loss_fn):
        """Step 4: go through every training batch once and update the weights."""
        model.train()
        total_loss = 0.0
        # pytorch batch handling thingy (128 images at a time)
        for images, labels in loader:
            images = images.to(self.device)  # move the batch to the GPU (or CPU)
            labels = labels.to(self.device)

            scores = model(images)  # predict (128, 20) scores
            loss = loss_fn(scores, labels)
            optimizer.zero_grad()  # clear the gradients from the last batch, pytorch accumulates them by default

            # backprop
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        # average loss per image
        return total_loss / len(loader.dataset)

    def evaluate(self, model, loader):
        """Step 5: MAP@3 of the model on all the images in loader."""
        model.eval()
        all_scores, all_labels = [], []
        # PyTorch records every calculation so backward() can compute gradients,
        # we dont need that here.
        with torch.no_grad():
            for images, labels in loader:
                scores = model(images.to(self.device))  # (batch, 20) scores
                all_scores.append(scores.cpu().numpy())  # back to the CPU, as numpy
                all_labels.append(labels.numpy())
        scores = np.concatenate(all_scores)  # (N, 20): one row of scores per image
        labels = np.concatenate(all_labels)  # (N,)
        return map_at_3(scores, labels)

    def train(self):
        """Step 6: train for self.epochs epochs, keep the weights with the best val MAP@3."""
        torch.manual_seed(self.seed)
        X, y, classes = self.load("train")
        train_loader = self.make_loader(X, y, shuffle=True)
        X, y, _ = self.load("val")
        val_loader = self.make_loader(X, y, shuffle=False)

        # created once, then reused for every epoch
        model = CNN(len(classes)).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)  # Adam optimizer
        loss_fn = nn.CrossEntropyLoss()

        best_map3 = -1.0
        best_weights = None
        history = []  # one entry per epoch, for plotting later
        for epoch in range(1, self.epochs + 1):
            loss = self.train_one_epoch(model, train_loader, optimizer, loss_fn)
            val_map3 = self.evaluate(model, val_loader)
            history.append({"epoch": epoch, "train_loss": loss, "val_map3": val_map3})
            print(f"epoch {epoch:2d}  train loss {loss:.4f}  val MAP@3 {val_map3:.4f}")

            if val_map3 > best_map3:  # best so far -> save a copy of the weights
                best_map3 = val_map3
                best_weights = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_weights)  # go back to the best epoch's weights
        print(f"best val MAP@3 {best_map3:.4f}")
        return model, history

    def run(self):
        """Step 7: train, test the best model once, and save the results."""
        model, history = self.train()

        X, y, _ = self.load("test")
        test_loader = self.make_loader(X, y, shuffle=False)
        test_map3 = self.evaluate(model, test_loader)
        print(f"TEST MAP@3 {test_map3:.4f}")

        results = {
            "model": "cnn",
            "mode": self.mode,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "epochs": self.epochs,
            "seed": self.seed,
            "best_val_map3": max(h["val_map3"] for h in history),
            "test_map3": test_map3,
            "history": history,
        }

        os.makedirs(self.results_dir, exist_ok=True)
        stamp = datetime.now().strftime("%m%d_%H%M")
        path = os.path.join(self.results_dir, f"cnn_{self.mode}_{stamp}.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        print("saved", path)
        return test_map3


if __name__ == "__main__":
    mode = "brightness"  # "regular" or "brightness"
    epochs = 6
    lr = 0.001
    batch_size = 128
    seed = 2026

    CNNTrainer(mode=mode, epochs=epochs, lr=lr, batch_size=batch_size, seed=seed).run()
