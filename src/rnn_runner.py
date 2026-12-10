import os

from rnn_base import RNN
from standard_rnn import StandardRNN
from lstm import LSTM

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
RESULT_DIR = os.path.join(ROOT_DIR, "results")

if __name__ == "__main__":
    # run Standard RNN
    standardRNN = RNN(StandardRNN, DATA_DIR, os.path.join(RESULT_DIR, "rnn"), 500, 2, 128, 20, 0.001, 0.3, 128, 42)
    rnn_results = standardRNN.run()
    
    # run LSTM RNN
    lstm = RNN(LSTM, DATA_DIR, os.path.join(RESULT_DIR, "lstm"), 500, 2, 128, 20, 0.001, 0.3, 128, 42)
    lstm_results = lstm.run()