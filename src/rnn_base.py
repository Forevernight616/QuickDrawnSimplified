import os
import json
import time
import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence
from utils import drawing_to_feature_map, RNNData, map_at_3, pad_longest_sequence

class RNN:

    def __init__(self, model, data_dir: str = "data/processed", out_dir: str = "results/rnn",
                 per_class: int = 500, layers: int = 2, batch_size: int = 128, epochs: int = 20,
                 learning_rate: float = 0.001, dropout = 0.3, hidden_dim: int = 128, seed: int = 42) -> None:
        self.model = model
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.per_class = per_class
        self.layers = layers
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(self.out_dir, exist_ok = True)

    def score(self, scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        """Score one split: MAP@3 and top-1 accuracy."""
        predictions = scores.argmax(axis = 1)  # predicted scores per class
        return {"map3": map_at_3(scores, labels),
                "accuracy": float((predictions == labels).mean())}

    def evaluate_scores(self, model, loader, criteria = None):
        model.eval()
        scores, labels = [], []
        overall_loss = 0.0
        sample_count = 0
        with torch.no_grad():
            for curr_x, lengths, curr_y in loader:
                curr_x = curr_x.to(self.device)
                curr_y = curr_y.to(self.device)
                curr_scores = model(curr_x, lengths)
                if criteria is not None:
                    curr_loss = criteria(curr_scores, curr_y)
                    overall_loss += curr_loss.item() * len(curr_y)
                scores.append(curr_scores.cpu().numpy())
                labels.append(curr_y.cpu().numpy())
                sample_count += len(curr_y)
        scores = np.concatenate(scores, axis = 0)
        labels = np.concatenate(labels, axis = 0)
        scoring_metrics = self.score(scores, labels)
        if criteria is not None:
            scoring_metrics["loss"] = overall_loss / sample_count
        return scoring_metrics

    def training_loss(self, model, curr_x, lengths, curr_y, criteria):
        """Loss for one training batch: one prediction per drawing, made after the whole drawing."""
        return criteria(model(curr_x, lengths), curr_y)

    def pad_longest_sequence(self, batch):
        sequences, labels = zip(*batch)
        lengths = torch.tensor([len(i) for i in sequences], dtype = torch.long)
        sequences = pad_sequence(sequences, batch_first = True, padding_value = 0.0)
        labels = torch.stack(labels)
        return sequences, lengths, labels

    def load_data(self, data_dir, batch_size, per_class, seed):
        rng = np.random.default_rng(seed)
        data = np.load(os.path.join(data_dir, "train_images.npz"), allow_pickle = True)
        classes = data["classes"].tolist()
        train = RNNData(os.path.join(data_dir, "train.ndjson"), classes)
        val = RNNData(os.path.join(data_dir, "val.ndjson"), classes)
        test = RNNData(os.path.join(data_dir, "test.ndjson"), classes)

        # print("Before sampling:")
        # print("Train:", len(train))
        # print("Val:", len(val))
        # print("Test:", len(test))

        train.sample(per_class, rng)
        train_data_loader = DataLoader(train, batch_size = batch_size, shuffle = True, collate_fn = self.pad_longest_sequence)
        val_data_loader = DataLoader(val, batch_size = batch_size, shuffle = False, collate_fn = self.pad_longest_sequence)
        test_data_loader = DataLoader(test, batch_size = batch_size, shuffle = False, collate_fn = self.pad_longest_sequence)
        return train_data_loader, val_data_loader, test_data_loader, classes

    def run(self) -> dict:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        train_loader, val_loader, test_loader, classes = self.load_data(self.data_dir, self.batch_size, per_class = self.per_class, seed = self.seed)
        class_count = len(classes)

        model = self.model(
            input_size = 3,
            layers = self.layers,
            dropout = self.dropout,
            hidden_dim = self.hidden_dim,
            classes = class_count
        ).to(self.device)

        num_params = sum(p.numel()
                         for p in model.parameters()
                         if p.requires_grad)
        criteria = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr = self.learning_rate)
        best_val_accuracy, best_state, history = -1.0, None, []

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.time()

        for curr_epoch in range(self.epochs):
            model.train()
            overall_loss = 0.0
            sample_count = 0
            for curr_x, lengths, curr_y in train_loader:
                curr_x = curr_x.to(self.device)
                curr_y = curr_y.to(self.device)
                optimizer.zero_grad()
                loss = self.training_loss(model, curr_x, lengths, curr_y, criteria)
                loss.backward()
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                overall_loss += loss.item() * len(curr_y)
                sample_count += len(curr_y)
            train_loss = overall_loss / sample_count
            val_scoring_metrics = self.evaluate_scores(model, val_loader, criteria)
            history.append({
                "epoch" : curr_epoch + 1,
                "train_loss" : train_loss,
                "val_loss" : val_scoring_metrics["loss"],
                "val_accuracy" : val_scoring_metrics["accuracy"],
                "val_map3" : val_scoring_metrics["map3"]
            })
            if val_scoring_metrics["accuracy"] > best_val_accuracy:
                best_val_accuracy = val_scoring_metrics["accuracy"]
                best_state = {
                    key: val.detach().cpu().clone()
                    for key, val in model.state_dict().items()
                }

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - start_time

        # roll back to the best saved validation state
        if best_state is not None:
            model.load_state_dict(best_state)
        train_scoring_metrics = self.evaluate_scores(model, train_loader)
        val_scoring_metrics = self.evaluate_scores(model, val_loader)
        test_scoring_metrics = self.evaluate_scores(model, test_loader)

        results = {"model" : self.model.__name__,
                   "per_class" : self.per_class,
                   "layers" : self.layers,
                   "batch_size" : self.batch_size,
                   "epochs" : self.epochs,
                   "learning_rate" : self.learning_rate,
                   "dropout" : self.dropout,
                   "hidden_dim" : self.hidden_dim,
                   "train_seconds" : round(train_time, 1),
                   "train" : train_scoring_metrics,
                   "val" : val_scoring_metrics,
                   "test" : test_scoring_metrics,
                   "history" : history}
        print(json.dumps(results, indent = 2))

        os.makedirs(self.out_dir, exist_ok = True)
        name = f"lstm_n{self.per_class}_l{self.layers}_lr{self.learning_rate}_e{self.epochs}.json" if self.out_dir.endswith("lstm") else f"rnn_n{self.per_class}_l{self.layers}_lr{self.learning_rate}_e{self.epochs}.json"
        with open(os.path.join(self.out_dir, name), "w") as file:
            json.dump(results, file, indent = 2)
        return results