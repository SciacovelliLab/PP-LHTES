"""
GRU surrogate of the LHTES store.

The initial state (e.g. the initial SoC) is encoded into the initial hidden
state of a GRU, which then reads the input sequence (e.g. `T_htf_in`,
`m_dot`, `dT_htf_in`) and maps every hidden state to the targets (e.g. SoC)
with a linear layer:

    h_0 = tanh(W_ic * x_0 + b_ic)
    h_t = GRU(x_t, h_{t-1})
    y_t = W_out * h_t + b_out

Train it with `training.train` and a loss from `loss_function`. Any other model
with the same interface can be trained the same way (see `training`).
"""

import torch.nn as nn


class GRUSurrogate(nn.Module):
    """GRU with an initial-state encoder and a linear output layer."""

    def __init__(self, n_features, n_initial, hidden_size, num_layers, n_targets):
        """
        Args:
            n_features (int): Number of input features per time step.
            n_initial (int): Number of initial-state values.
            hidden_size (int): GRU hidden size.
            num_layers (int): Number of stacked GRU layers.
            n_targets (int): Number of predicted outputs per time step.
        """
        super().__init__()
        self.num_layers = num_layers
        self.ic_encoder = nn.Sequential(nn.Linear(n_initial, hidden_size), nn.Tanh())
        self.gru = nn.GRU(n_features, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, n_targets)

    def forward(self, x, x0):
        """
        Args:
            x (torch.Tensor): Inputs `(B, T, n_features)`.
            x0 (torch.Tensor): Initial state `(B, n_initial)`.

        Returns:
            torch.Tensor: Predictions `(B, T, n_targets)`.
        """
        h0 = self.ic_encoder(x0).unsqueeze(0).repeat(self.num_layers, 1, 1)
        out, _ = self.gru(x, h0.contiguous())
        return self.fc(out)
