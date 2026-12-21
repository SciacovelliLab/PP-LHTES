"""
Training, loading and prediction of a surrogate model (error metrics of the
predictions: `src.Postprocessing.error_metrics`).

Nothing here depends on a specific model or loss; they only need to follow
these interfaces:

- model: an `nn.Module` built as `model_class(**architecture)` and called as
  `model(x, x0)`, with inputs `x` `(B, T, n_features)` and initial state
  `x0` `(B, n_initial)`, returning predictions `(B, T, n_targets)`
  (e.g. `gru_model.GRUSurrogate`),
- loss: a callable `loss_fn(pred, y, x) -> (loss, terms)` (see `loss_function`),
- data: datasets whose items are `(x, x0, y)` (e.g.
  `data_handling.LHTESDataset`).

Training uses Adam with early stopping on the validation loss. The best
model is saved as a checkpoint with its weights, class name, architecture,
training settings, and any extra information passed by the caller (e.g.
feature names and normalisation statistics).
"""

import dataclasses

import numpy as np
import torch
from torch.utils.data import DataLoader


# =============================================================================
# Training
# =============================================================================


@dataclasses.dataclass
class TrainingConfig:
    """Training hyper-parameters (the model's own are in its architecture).

    Attributes:
        batch_size (int): Cycles per mini-batch.
        lr (float): Adam learning rate.
        max_epochs (int): Maximum number of epochs.
        patience (int): Epochs without validation improvement before stopping.
        seed (int): Seed of the weight initialisation and batch shuffling.
        device (str): `cpu`, `cuda`, or `auto` (cuda if available).
    """

    batch_size: int = 8
    lr: float = 1e-2
    max_epochs: int = 200
    patience: int = 10
    seed: int = 3
    device: str = "auto"

    def torch_device(self):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over `loader`; updates the weights if an optimizer is given.

    Returns:
        tuple[float, dict[str, float]]: Mean loss, and mean of each loss term.
    """
    training = optimizer is not None
    model.train(training)
    loss_sum, term_sums = 0.0, {}
    with torch.set_grad_enabled(training):
        for x, x0, y in loader:
            x, x0, y = x.to(device), x0.to(device), y.to(device)
            loss, terms = loss_fn(model(x, x0), y, x)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item()
            for name, value in terms.items():
                term_sums[name] = term_sums.get(name, 0.0) + value

    n_batches = len(loader)
    return loss_sum / n_batches, {name: s / n_batches for name, s in term_sums.items()}


def train(
    model_class,
    architecture,
    datasets,
    loss_fn,
    config,
    checkpoint_path,
    checkpoint_info=None,
    log=print,
):
    """Train a model with early stopping; save the best one as a checkpoint.

    Args:
        model_class (type[torch.nn.Module]): Model to train, e.g.
            `GRUSurrogate`.
        architecture (dict): Keyword arguments of `model_class`.
        datasets (dict[str, Dataset]): Must contain `train` and `val`.
        loss_fn (callable): `loss_fn(pred, y, x) -> (loss, terms)`.
        config (TrainingConfig): Training hyper-parameters.
        checkpoint_path (str or pathlib.Path): Where the best model is saved.
        checkpoint_info (dict): Extra entries saved in the checkpoint, e.g.
            the feature names and normalisation statistics needed to use the
            model later.
        log (callable): Receives one progress message per epoch (and the
            final summary); `None` for silent training.

    Returns:
        list[dict]: Per-epoch history: `epoch`, `train_loss`, `train_<term>`
        for each loss term, `val_loss`, and `val_<term>` for each loss term.
    """
    log = log or (lambda message: None)
    device = config.torch_device()
    torch.manual_seed(config.seed)  # weight initialisation and shuffling
    train_loader = DataLoader(datasets["train"], batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=config.batch_size)

    model = model_class(**architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    history = []
    best_val_loss, epochs_without_improvement = float("inf"), 0
    for epoch in range(1, config.max_epochs + 1):
        train_loss, train_terms = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_terms = run_epoch(model, val_loader, loss_fn, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"train_{name}": value for name, value in train_terms.items()},
                "val_loss": val_loss,
                **{f"val_{name}": value for name, value in val_terms.items()},
            }
        )
        terms_text = ", ".join(f"{name} {value:.2e}" for name, value in train_terms.items())
        log(
            f"epoch {epoch:03d} | train {train_loss:.6f}"
            + (f" ({terms_text})" if terms_text else "")
            + f" | val {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss, epochs_without_improvement = val_loss, 0
            torch.save(
                {
                    **(checkpoint_info or {}),
                    "model_class": model_class.__name__,
                    "architecture": architecture,
                    "state_dict": model.state_dict(),
                    "training_config": dataclasses.asdict(config),
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                log(f"early stopping at epoch {epoch}")
                break

    log(f"best validation loss: {best_val_loss:.6f}")
    return history


# =============================================================================
# Loading and prediction
# =============================================================================


def load_model(checkpoint_path, model_class, device="cpu"):
    """Rebuild a trained model from its checkpoint.

    Args:
        checkpoint_path (str or pathlib.Path): Checkpoint written by `train`.
        model_class (type[torch.nn.Module]): Class of the trained model
            (its name is stored in `checkpoint["model_class"]`).
        device (str or torch.device): Device to load the model on.

    Returns:
        tuple[torch.nn.Module, dict]: Model (in eval mode) and the full
        checkpoint. Normalisation statistics saved through
        `checkpoint_info` can be rebuilt with e.g.
        `NormStats.from_dict(checkpoint["stats"])`.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = model_class(**checkpoint["architecture"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def predict(model, dataset, stats, device="cpu"):
    """Predict every cycle of a dataset, in physical units.

    Returns:
        tuple[list[numpy.ndarray], list[numpy.ndarray]]: Predictions and
        true targets, one `(T, n_targets)` array per cycle.
    """
    predictions, truths = [], []
    with torch.no_grad():
        for x, x0, y in DataLoader(dataset, batch_size=1):
            pred = model(x.to(device), x0.to(device)).squeeze(0).cpu().numpy()
            predictions.append(stats.denormalise_target(pred))
            truths.append(stats.denormalise_target(y.squeeze(0).numpy()))
    return predictions, truths
