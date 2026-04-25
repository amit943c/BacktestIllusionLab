"""Signal generators — random, noisy, permutation, and weak-synthetic factories."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.signals.base import Signal, SignalMetadata
from src.utils.reproducibility import get_rng


# ---------------------------------------------------------------------------
# Pure random signals
# ---------------------------------------------------------------------------

def random_normal_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    **params,
) -> Signal:
    """Generate i.i.d. standard normal scores for each date × ticker."""
    rng = get_rng(seed)
    scores = pd.DataFrame(
        rng.standard_normal(prices.shape),
        index=prices.index,
        columns=prices.columns,
    )
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "random_normal", seed, params),
    )


def random_uniform_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    **params,
) -> Signal:
    """Generate i.i.d. uniform [0, 1] scores for each date × ticker."""
    rng = get_rng(seed)
    scores = pd.DataFrame(
        rng.uniform(size=prices.shape),
        index=prices.index,
        columns=prices.columns,
    )
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "random_uniform", seed, params),
    )


def random_rank_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    **params,
) -> Signal:
    """Assign random cross-sectional ranks each day."""
    rng = get_rng(seed)
    raw = pd.DataFrame(
        rng.standard_normal(prices.shape),
        index=prices.index,
        columns=prices.columns,
    )
    scores = raw.rank(axis=1, pct=True)
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "random_rank", seed, params),
    )


# ---------------------------------------------------------------------------
# Noisy factor signals
# ---------------------------------------------------------------------------

def noisy_momentum_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    noise_scale: float = 2.0,
    lookback: int = 60,
    **params,
) -> Signal:
    """Momentum factor (trailing return) drowned in additive noise."""
    rng = get_rng(seed)
    momentum = prices.pct_change(lookback)
    noise = pd.DataFrame(
        rng.standard_normal(prices.shape) * noise_scale,
        index=prices.index,
        columns=prices.columns,
    )
    scores = momentum + noise
    all_params = {"noise_scale": noise_scale, "lookback": lookback, **params}
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "noisy_momentum", seed, all_params),
    )


def noisy_meanreversion_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    noise_scale: float = 2.0,
    lookback: int = 20,
    **params,
) -> Signal:
    """Mean-reversion z-score drowned in additive noise."""
    rng = get_rng(seed)
    rolling_mean = prices.rolling(lookback).mean()
    rolling_std = prices.rolling(lookback).std()
    zscore = -(prices - rolling_mean) / (rolling_std + 1e-8)
    noise = pd.DataFrame(
        rng.standard_normal(prices.shape) * noise_scale,
        index=prices.index,
        columns=prices.columns,
    )
    scores = zscore + noise
    all_params = {"noise_scale": noise_scale, "lookback": lookback, **params}
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "noisy_meanreversion", seed, all_params),
    )


# ---------------------------------------------------------------------------
# Permutation-based signals
# ---------------------------------------------------------------------------

def permuted_momentum_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    lookback: int = 60,
    **params,
) -> Signal:
    """Compute real momentum, then shuffle cross-sectional ranks each day."""
    rng = get_rng(seed)
    momentum = prices.pct_change(lookback)
    scores = momentum.copy()
    for i in range(len(scores)):
        row = scores.iloc[i].values.copy()
        rng.shuffle(row)
        scores.iloc[i] = row
    all_params = {"lookback": lookback, **params}
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "permuted_momentum", seed, all_params),
    )


def permuted_shuffle_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    **params,
) -> Signal:
    """Randomly permute factor assignments across tickers each day."""
    rng = get_rng(seed)
    raw = prices.pct_change(20)
    indices = np.arange(raw.shape[1])
    scores = raw.copy()
    for i in range(len(scores)):
        perm = rng.permutation(indices)
        scores.iloc[i] = raw.iloc[i].values[perm]
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "permuted_shuffle", seed, params),
    )


# ---------------------------------------------------------------------------
# Weak synthetic signals
# ---------------------------------------------------------------------------

def weak_synthetic_signal(
    prices: pd.DataFrame,
    signal_id: int,
    seed: int,
    snr: float = 0.05,
    lookback: int = 40,
    **params,
) -> Signal:
    """A tiny true signal buried under heavy noise.

    The signal-to-noise ratio (snr) controls how much of the true
    momentum bleeds through.  At snr=0.05 the signal is nearly
    undetectable in any single cross-section.
    """
    rng = get_rng(seed)
    true_signal = prices.pct_change(lookback)
    noise = pd.DataFrame(
        rng.standard_normal(prices.shape),
        index=prices.index,
        columns=prices.columns,
    )
    scores = snr * true_signal + (1 - snr) * noise
    all_params = {"snr": snr, "lookback": lookback, **params}
    return Signal(
        scores=scores,
        metadata=SignalMetadata(signal_id, "weak_synthetic", seed, all_params),
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SIGNAL_REGISTRY = {
    "random_normal": random_normal_signal,
    "random_uniform": random_uniform_signal,
    "random_rank": random_rank_signal,
    "noisy_momentum": noisy_momentum_signal,
    "noisy_meanreversion": noisy_meanreversion_signal,
    "permuted_momentum": permuted_momentum_signal,
    "permuted_shuffle": permuted_shuffle_signal,
    "weak_synthetic": weak_synthetic_signal,
}
