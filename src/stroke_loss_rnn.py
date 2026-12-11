"""Novelty for the RNN: a loss after every stroke, with later strokes mattering more.

Normal RNN: the model reads the whole drawing, guesses once at the end, and gets one loss.
Here:       the model also guesses at the end of every stroke. Each guess gets a loss, and
            stroke k of K gets weight k / (1 + 2 + ... + K), so the weights add up to 1 and
            the last stroke (the full drawing) counts the most.

Only training changes. The model is the same StandardRNN (same layers and size), and it is
tested exactly like the normal RNN: one guess after the whole drawing.
"""
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from rnn_base import RNN
from standard_rnn import StandardRNN


class StrokeRNN(StandardRNN):
    def forward_every_step(self, batch, lengths):
        """Class scores after every point of the drawing: shape (drawings, points, classes)."""
        packed = pack_padded_sequence(batch, lengths.cpu(), batch_first = True, enforce_sorted = False)
        outputs, _ = self.rnn(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first = True, total_length = batch.size(1))
        return self.fc(self.dropout(outputs))


class StrokeLossRNN(RNN):
    def training_loss(self, model, curr_x, lengths, curr_y, criteria):
        scores = model.forward_every_step(curr_x, lengths)          # (B, T, classes)

        # The 3rd input number is 1 on the last point of each stroke (0 everywhere else, padding too).
        stroke_end = curr_x[:, :, 2]                                 # (B, T)
        stroke_number = torch.cumsum(stroke_end, dim = 1) * stroke_end   # 1, 2, ..., K at stroke ends
        total = stroke_end.sum(dim = 1, keepdim = True)              # K strokes per drawing
        weights = stroke_number / (total * (total + 1) / 2)          # k / (1 + ... + K)

        # Loss of every guess, against the drawing's true class.
        labels = curr_y.unsqueeze(1).expand(-1, scores.size(1))      # (B, T)
        losses = F.cross_entropy(scores.transpose(1, 2), labels, reduction = "none")  # (B, T)
        return (weights * losses).sum(dim = 1).mean()
