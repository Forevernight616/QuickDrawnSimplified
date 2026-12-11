"""Best standard RNN vs. the same RNN trained with the per-stroke loss (novelty), on all training data.

Settings chosen by validation accuracy in a short comparison (8 epochs, 3500 drawings/class):
  2 layers, hidden 128, lr 0.001 -> val acc 0.556
  2 layers, hidden 256, lr 0.001 -> val acc 0.602   <- best
  1 layer,  hidden 256, lr 0.001 -> val acc 0.588
  2 layers, hidden 128, lr 0.003 -> val acc 0.332   (unstable)
"""
import os

from rnn_base import RNN
from standard_rnn import StandardRNN
from stroke_loss_rnn import StrokeLossRNN, StrokeRNN

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
RESULT_DIR = os.path.join(ROOT_DIR, "results")

# per_class, layers, batch_size, epochs, learning_rate, dropout, hidden_dim, seed
SETTINGS = (3500, 2, 128, 30, 0.001, 0.3, 256, 42)

if __name__ == "__main__":
    RNN(StandardRNN, DATA_DIR, os.path.join(RESULT_DIR, "rnn"), *SETTINGS).run()
    StrokeLossRNN(StrokeRNN, DATA_DIR, os.path.join(RESULT_DIR, "rnn_stroke"), *SETTINGS).run()
