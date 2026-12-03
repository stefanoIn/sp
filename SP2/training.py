"""Chronological preparation, full-BPTT training and checkpoint evaluation."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch


def mse(y, prediction):
    if y.shape != prediction.shape:
        raise ValueError(f"MSE shape mismatch: {y.shape} vs {prediction.shape}")
    return (y - prediction).square().mean()


def prepare_data(trajectory, device):
    """Split next-observation pairs 80/10/10 without shuffling."""
    trajectory = np.asarray(trajectory)
    if trajectory.ndim != 2 or trajectory.shape[1] != 1:
        raise ValueError("Expected scalar states with shape (N+1, 1).")
    X, Y = trajectory[:-1], trajectory[1:]
    n_train, n_val = int(0.8 * len(X)), int(0.1 * len(X))
    if min(n_train, n_val, len(X) - n_train - n_val) < 1:
        raise ValueError("Every split must contain at least one transition.")
    boundaries = (0, n_train, n_train + n_val, len(X))
    data = {}
    for name, start, stop in zip(("train", "val", "test"), boundaries, boundaries[1:]):
        data[name] = tuple(torch.as_tensor(a[start:stop], dtype=torch.float32,
                                          device=device) for a in (X, Y))
    return data, boundaries


def _sync(model):
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize(next(model.parameters()).device)


def train_model(model, data, lr=1e-2, max_epochs=10000, val_every=25,
                patience=100, min_delta=1e-4, chunk_size=32000, verbose=True):
    """Stop on a validation plateau, then restore the absolute best checkpoint.

    Loss histories are measured after the update at validation checkpoints.
    Global gradient norms are measured before the update at every epoch.
    Patience counts validation checks; min_delta is a relative improvement.
    """
    if lr <= 0 or min(max_epochs, val_every, patience) < 1 or not 0 <= min_delta < 1:
        raise ValueError("Invalid training parameters.")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_train, Y_train = data["train"]
    X_val, Y_val = data["val"]
    history = {key: [] for key in ("loss_epochs", "train_mse", "val_mse",
                                   "gradient_epochs", "gradient_norm")}
    best_loss = float("inf")
    improvement_reference = float("inf")
    stale_checks = 0
    best_state, best_epoch = None, None
    reason = "max_epochs"
    _sync(model)
    started = perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        prediction, _ = model(X_train, chunk_size=chunk_size)
        loss = mse(Y_train, prediction)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
        loss.backward()
        norm = torch.stack([p.grad.detach().square().sum()
                            for p in model.parameters() if p.grad is not None]).sum().sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient at epoch {epoch}.")
        history["gradient_epochs"].append(epoch)
        history["gradient_norm"].append(norm.item())
        optimizer.step()
        del prediction, loss, norm

        if epoch % val_every != 0 and epoch != max_epochs:
            continue
        model.eval()
        with torch.no_grad():
            train_prediction, h = model(X_train, chunk_size=chunk_size)
            val_prediction, _ = model(X_val, h, chunk_size=chunk_size)
            train_loss = mse(Y_train, train_prediction).item()
            val_loss = mse(Y_val, val_prediction).item()
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite evaluation loss at epoch {epoch}.")
        history["loss_epochs"].append(epoch)
        history["train_mse"].append(train_loss)
        history["val_mse"].append(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(model.state_dict())
        if val_loss < improvement_reference * (1 - min_delta):
            improvement_reference = val_loss
            stale_checks = 0
        else:
            stale_checks += 1
        if verbose:
            print(f"epoch {epoch}/{max_epochs}: train={train_loss:.7g}, "
                  f"val={val_loss:.7g}, patience={stale_checks}/{patience}", flush=True)
        if stale_checks >= patience:
            reason = "early_stopping"
            break

    model.load_state_dict(best_state)
    _sync(model)
    metrics = {"best_val_mse": best_loss, "best_epoch": best_epoch,
               "epochs_executed": epoch, "stopping_reason": reason,
               "training_seconds": perf_counter() - started}
    return metrics, {k: np.asarray(v) for k, v in history.items()}


def evaluate_model(model, data, chunk_size=32000):
    """Recompute train -> validation -> test states with restored parameters."""
    model.eval()
    metrics, predictions, h = {}, {}, None
    with torch.no_grad():
        for split in ("train", "val", "test"):
            X, Y = data[split]
            prediction, h = model(X, h, chunk_size=chunk_size)
            metrics[f"{split}_mse"] = mse(Y, prediction).item()
            metrics[f"persistence_{split}_mse"] = mse(Y, X).item()
            predictions[f"{split}_prediction"] = prediction.cpu().numpy()
    return metrics, predictions
