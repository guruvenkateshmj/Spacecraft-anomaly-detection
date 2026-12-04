"""The LSTM forecaster from telemanom's modeling.py, in PyTorch.

The Keras original, layer by layer:

    LSTM(80, return_sequences=True)
    Dropout(0.3)
    LSTM(80)
    Dropout(0.3)
    Dense(10)                 # one output per future step
    Activation('linear')

My first version had two mistakes against this: no dropout after the second
LSTM, and a single output instead of 10.

nn.LSTM(num_layers=2, dropout=0.3) puts dropout between the two layers only,
which covers the first Dropout. The second one I add myself.

I also copy Keras's starting weights, because PyTorch's defaults differ:
    input weights      glorot (xavier) uniform
    recurrent weights  orthogonal
    biases             zero, except the forget gate which starts at 1
Starting the forget gate at 1 means the cell keeps its memory by default
early in training instead of wiping it.

One thing I can't match without writing my own LSTM: Keras 2.x of that era
used hard_sigmoid for the gates, PyTorch uses the real sigmoid. Small
difference, but it's on the limitations list.
"""

import torch
from torch import nn


class TelemetryLSTM(nn.Module):
    def __init__(self, n_features, hidden=80, layers=2, dropout=0.3, n_predictions=10):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout,          # between layer 1 and layer 2
            batch_first=True,         # tensors are (batch, time, features)
        )
        self.dropout = nn.Dropout(dropout)   # after layer 2
        self.head = nn.Linear(hidden, n_predictions)
        self._keras_init(hidden)

    def _keras_init(self, hidden):
        for name, weights in self.lstm.named_parameters():
            if name.startswith("weight_ih"):
                nn.init.xavier_uniform_(weights)
            elif name.startswith("weight_hh"):
                nn.init.orthogonal_(weights)
            elif name.startswith("bias"):
                nn.init.zeros_(weights)
                # PyTorch stores the gates as [input, forget, cell, output],
                # 80 rows each, and has TWO bias vectors that get added. I set
                # the forget slice of only one of them so the total is 1.
                if name.startswith("bias_ih"):
                    weights.data[hidden:2 * hidden] = 1.0
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        output, _ = self.lstm(x)          # (batch, 250, 80)
        last_step = output[:, -1, :]      # state after the last step
        return self.head(self.dropout(last_step))   # (batch, 10)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
