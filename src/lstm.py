import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

class LSTM(nn.Module):
    
    def __init__(self, input_size: int = 3, layers: int = 2, dropout: float = 0.3,
                 hidden_dim: int = 128, classes: int = 20):
        super().__init__()
        
        self.lstm = nn.LSTM(input_size, hidden_dim, layers, batch_first = True, dropout = dropout if layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, classes)
        
    def forward(self, batch, lengths):
        packed_padded_sequence = pack_padded_sequence(batch, lengths.cpu(), batch_first = True, enforce_sorted = False)
        _, (hidden_state, _) = self.lstm(packed_padded_sequence) # cell state is used internally, we can ignore it
        output = hidden_state[-1]
        return self.fc(self.dropout(output))