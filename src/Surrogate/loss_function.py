"""
Loss functions for `training.train`.

A loss is any callable

    loss, terms = loss_fn(pred, y, x)

where
- `pred`, `y` (torch.Tensor): normalised prediction and target
  `(B, T, n_targets)`,
- `x` (torch.Tensor): normalised inputs `(B, T, n_features)`,
- `loss` (torch.Tensor): the scalar to minimise,
- `terms` (dict[str, float]): parts of the loss to log per epoch (can be
  empty).

A loss only sees the model's output, so it works with any model.
"""

import torch
import torch.nn as nn


class MSEWithMonotonicity:
    """MSE + monotonicity penalty on the predicted SoC.

        loss = MSE(pred, y) + lambda_mono * mean(relu(-step * sign(T_htf_in - T_m)))

    Monotonicity: each predicted SoC step must have the sign of
    `T_htf_in - T_m`. Physically, the store charges (SoC rises) when the HTF
    is hotter than the PCM melting temperature, and discharges when it is
    colder. The step is taken on the normalised prediction; its sign is the
    same as in physical units.

    With `lambda_mono = 0` this is a plain MSE.
    """

    def __init__(self, features, targets, stats, lambda_mono=0.0, T_m=None, mono_target="SoC"):
        """
        Args:
            features, targets (sequence[str]): Input and target names of the
                datasets, to locate `T_htf_in` and the penalised target.
            stats (NormStats): Normalisation statistics, to convert `T_htf_in`
                back to °C.
            lambda_mono (float): Weight of the monotonicity penalty (0: MSE
                only).
            T_m (float): PCM melting temperature [°C]; needed when
                `lambda_mono > 0`.
            mono_target (str): Target the penalty applies to.
        """
        self.lambda_mono = lambda_mono
        self.T_m = T_m
        if lambda_mono == 0.0:
            return

        if T_m is None:
            raise ValueError("The monotonicity penalty needs `T_m`")
        if "T_htf_in" not in features:
            raise ValueError("The monotonicity penalty needs 'T_htf_in' among the features")
        if mono_target not in targets:
            raise ValueError(f"The monotonicity penalty needs '{mono_target}' among the targets")
        self.mono_index = list(targets).index(mono_target)
        self.T_index = list(features).index("T_htf_in")
        self.T_mean = float(stats.input_mean[self.T_index])
        self.T_std = float(stats.input_std[self.T_index])

    def __call__(self, pred, y, x):
        mse = nn.functional.mse_loss(pred, y)
        if self.lambda_mono == 0.0:
            return mse, {"mse": mse.item(), "mono": 0.0}

        T_htf_in = x[..., self.T_index] * self.T_std + self.T_mean  # back to °C
        soc = pred[..., self.mono_index]
        step = soc[:, 1:] - soc[:, :-1]  # (B, T-1)
        charge_sign = torch.sign(T_htf_in[:, :-1] - self.T_m)  # +1 charge, -1 discharge

        # Penalise steps that oppose the thermodynamic direction.
        mono = torch.relu(-step * charge_sign).mean()
        return mse + self.lambda_mono * mono, {"mse": mse.item(), "mono": mono.item()}
