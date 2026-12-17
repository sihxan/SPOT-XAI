"""ROI mapping and supervised readouts for the two-frame analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch


class ProbeContractError(ValueError):
    pass


@dataclass(frozen=True)
class ROIMap:
    temporal_group_zero_based: int
    merged_grid_hw: tuple[int, int]
    flat_indices: np.ndarray
    normalized_weights: np.ndarray


def positive_overlap_roi(
    bbox_xyxy: Sequence[float],
    source_wh: tuple[int, int],
    grid_thw: Sequence[int],
    query_position_one_based: int,
    *,
    spatial_merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> ROIMap:
    """Map a source bbox to post-merger video tokens by positive-area overlap."""
    if len(bbox_xyxy) != 4 or len(grid_thw) != 3:
        raise ProbeContractError("bbox/grid rank")
    sw, sh = map(int, source_wh)
    gt, gh, gw = map(int, grid_thw)
    if sw <= 0 or sh <= 0 or min(gt, gh, gw) <= 0:
        raise ProbeContractError("nonpositive source/grid")
    if gh % spatial_merge_size or gw % spatial_merge_size:
        raise ProbeContractError("grid not divisible by spatial merge")
    source_frames = gt * temporal_patch_size
    if not 1 <= int(query_position_one_based) <= source_frames:
        raise ProbeContractError("query outside temporal roster")
    x0, y0, x1, y1 = map(float, bbox_xyxy)
    if not all(np.isfinite([x0, y0, x1, y1])) or not (0 <= x0 < x1 <= sw and 0 <= y0 < y1 <= sh):
        raise ProbeContractError("invalid source bbox")

    mh, mw = gh // spatial_merge_size, gw // spatial_merge_size
    # Work in normalized coordinates so the mapping follows the realized grid
    # without assuming that a source pixel survives resize exactly.
    bx0, by0, bx1, by1 = x0 / sw, y0 / sh, x1 / sw, y1 / sh
    indices: list[int] = []
    weights: list[float] = []
    temporal = (int(query_position_one_based) - 1) // temporal_patch_size
    for row in range(mh):
        cy0, cy1 = row / mh, (row + 1) / mh
        oh = max(0.0, min(by1, cy1) - max(by0, cy0))
        if oh <= 0:
            continue
        for col in range(mw):
            cx0, cx1 = col / mw, (col + 1) / mw
            ow = max(0.0, min(bx1, cx1) - max(bx0, cx0))
            if ow > 0:
                indices.append(temporal * mh * mw + row * mw + col)
                weights.append(ow * oh)
    if not indices or sum(weights) <= 0:
        raise ProbeContractError("empty positive-overlap ROI")
    array = np.asarray(weights, dtype=np.float64)
    array /= array.sum()
    return ROIMap(temporal, (mh, mw), np.asarray(indices, dtype=np.int64), array)


def pool_roi(features: torch.Tensor, mapping: ROIMap) -> torch.Tensor:
    if features.ndim != 2 or features.shape[0] <= int(mapping.flat_indices.max()):
        raise ProbeContractError("feature/token shape mismatch")
    index = torch.as_tensor(mapping.flat_indices, device=features.device)
    weight = torch.as_tensor(
        mapping.normalized_weights, device=features.device, dtype=torch.float32
    )
    selected = features.index_select(0, index).to(torch.float32)
    result = (selected * weight[:, None]).sum(0)
    if not torch.isfinite(result).all():
        raise ProbeContractError("nonfinite pooled feature")
    return result


def background_pool(
    features: torch.Tensor,
    protected_mapping: ROIMap,
    grid_thw: Sequence[int],
    *,
    moat_cells: int = 1,
) -> torch.Tensor | None:
    """Average tokens outside the protected window and its one-cell border."""
    gt, _, _ = map(int, grid_thw)
    mh, mw = protected_mapping.merged_grid_hw
    local = protected_mapping.flat_indices - protected_mapping.temporal_group_zero_based * mh * mw
    rows, cols = local // mw, local % mw
    r0, r1 = max(0, int(rows.min()) - moat_cells), min(mh, int(rows.max()) + 1 + moat_cells)
    c0, c1 = max(0, int(cols.min()) - moat_cells), min(mw, int(cols.max()) + 1 + moat_cells)
    keep = []
    base = protected_mapping.temporal_group_zero_based * mh * mw
    for row in range(mh):
        for col in range(mw):
            if not (r0 <= row < r1 and c0 <= col < c1):
                keep.append(base + row * mw + col)
    if not keep or not 0 <= protected_mapping.temporal_group_zero_based < gt:
        return None
    result = (
        features.index_select(0, torch.tensor(keep, device=features.device))
        .to(torch.float32)
        .mean(0)
    )
    if not torch.isfinite(result).all():
        raise ProbeContractError("nonfinite background feature")
    return result


@dataclass
class Standardizer:
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor) -> "Standardizer":
        value = x.to(torch.float32)
        scale = value.std(0, unbiased=False)
        return cls(value.mean(0), torch.where(scale > 0, scale, torch.ones_like(scale)))

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x.to(torch.float32) - self.mean) / self.scale


@dataclass
class LinearFit:
    weight: torch.Tensor
    bias: torch.Tensor
    l2: float
    finite: bool
    converged: bool
    termination: str
    iterations: int
    function_evaluations: int
    final_objective: float
    gradient_residual_linf: float
    dev_cross_entropy: float


def _cross_entropy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(logits, y.to(torch.long), reduction="mean")


def fit_linear_candidate(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_dev: torch.Tensor,
    y_dev: torch.Tensor,
    *,
    classes: int,
    l2: float,
    max_iter: int = 300,
) -> LinearFit:
    if x_train.ndim != 2 or len(x_train) != len(y_train) or len(x_dev) != len(y_dev):
        raise ProbeContractError("linear array shape")
    weight = torch.zeros(classes, x_train.shape[1], dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(classes, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )
    calls = 0
    loss_history: list[float] = []

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        loss = (
            _cross_entropy(x_train @ weight.T + bias, y_train) + float(l2) * weight.square().sum()
        )
        loss.backward()
        calls += 1
        loss_history.append(float(loss.detach().item()))
        return loss

    optimizer.step(closure)
    # Re-evaluate the exact optimized objective and its gradient.  Finite
    # parameters alone are not a convergence certificate.
    optimizer.zero_grad(set_to_none=True)
    final_loss = (
        _cross_entropy(x_train @ weight.T + bias, y_train) + float(l2) * weight.square().sum()
    )
    final_loss.backward()
    residual = max(float(weight.grad.abs().max().item()), float(bias.grad.abs().max().item()))
    state = optimizer.state.get(weight, {})
    iterations = int(state.get("n_iter", 0))
    evaluations = int(state.get("func_evals", calls))
    objective = float(final_loss.detach().item())
    with torch.no_grad():
        dev_ce = float(_cross_entropy(x_dev @ weight.T + bias, y_dev).item())
        finite = bool(
            torch.isfinite(weight).all()
            and torch.isfinite(bias).all()
            and np.isfinite(objective)
            and np.isfinite(residual)
            and np.isfinite(dev_ce)
        )
    objective_stable = len(loss_history) >= 2 and abs(loss_history[-1] - loss_history[-2]) <= 1e-9
    if finite and residual <= 1e-7:
        termination = "CONVERGED_GRADIENT"
    elif finite and iterations < max_iter and objective_stable:
        termination = "CONVERGED_OBJECTIVE_CHANGE"
    else:
        termination = "NOT_CONVERGED"
    return LinearFit(
        weight.detach(),
        bias.detach(),
        float(l2),
        finite,
        termination.startswith("CONVERGED_"),
        termination,
        iterations,
        evaluations,
        objective,
        residual,
        dev_ce,
    )


def choose_converged_linear(fits: Sequence[LinearFit]) -> LinearFit:
    eligible = [fit for fit in fits if fit.finite and fit.converged]
    if not eligible:
        raise ProbeContractError("no converged finite linear candidate")
    return min(eligible, key=lambda fit: (fit.dev_cross_entropy, -fit.l2))


def select_linear(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_dev: torch.Tensor,
    y_dev: torch.Tensor,
    *,
    classes: int = 10,
    l2_candidates: Iterable[float] = (1e-4, 1e-3, 1e-2, 1e-1),
) -> tuple[LinearFit, list[LinearFit]]:
    fits = [
        fit_linear_candidate(x_train, y_train, x_dev, y_dev, classes=classes, l2=v)
        for v in l2_candidates
    ]
    # Exact tie: larger L2 wins.
    selected = choose_converged_linear(fits)
    return selected, fits


@dataclass
class MLPFit:
    state_dict: dict[str, torch.Tensor]
    seed: int
    best_epoch: int
    dev_cross_entropy: float


def fit_mlp(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_dev: torch.Tensor,
    y_dev: torch.Tensor,
    *,
    seed: int,
    classes: int = 10,
    hidden: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    max_epochs: int = 100,
    patience: int = 10,
    min_delta: float = 1e-4,
) -> MLPFit:
    torch.manual_seed(int(seed))
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, classes)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(int(seed))
    best = float("inf")
    best_epoch = -1
    best_state = None
    stale = 0
    for epoch in range(max_epochs):
        order = torch.randperm(len(x_train), generator=generator)
        model.train()
        for begin in range(0, len(order), batch_size):
            idx = order[begin : begin + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = _cross_entropy(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(_cross_entropy(model(x_dev), y_dev).item())
        if value < best - min_delta:
            best, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None or not np.isfinite(best):
        raise ProbeContractError("MLP did not produce a finite checkpoint")
    return MLPFit(best_state, int(seed), best_epoch, best)


def predict_linear(fit: LinearFit, x: torch.Tensor) -> torch.Tensor:
    return (x.to(torch.float32) @ fit.weight.T + fit.bias).argmax(-1)
