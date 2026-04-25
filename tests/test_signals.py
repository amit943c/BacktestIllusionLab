"""Tests for signal generation framework."""

import numpy as np
import pandas as pd
import pytest

from src.signals.generators import (
    random_normal_signal,
    random_uniform_signal,
    random_rank_signal,
    noisy_momentum_signal,
    weak_synthetic_signal,
    SIGNAL_REGISTRY,
)
from src.signals.factory import generate_signals


@pytest.fixture
def sample_prices():
    """Create a small deterministic price DataFrame for testing."""
    dates = pd.bdate_range("2020-01-01", periods=200)
    np.random.seed(99)
    data = np.random.lognormal(0.0001, 0.02, (200, 5)).cumprod(axis=0) * 100
    return pd.DataFrame(data, index=dates, columns=["A", "B", "C", "D", "E"])


class TestSignalGenerators:
    def test_random_normal_shape(self, sample_prices):
        sig = random_normal_signal(sample_prices, signal_id=0, seed=42)
        assert sig.scores.shape == sample_prices.shape
        assert list(sig.scores.columns) == list(sample_prices.columns)

    def test_random_uniform_range(self, sample_prices):
        sig = random_uniform_signal(sample_prices, signal_id=1, seed=42)
        assert sig.scores.min().min() >= 0.0
        assert sig.scores.max().max() <= 1.0

    def test_random_rank_range(self, sample_prices):
        sig = random_rank_signal(sample_prices, signal_id=2, seed=42)
        assert sig.scores.min().min() >= 0.0
        assert sig.scores.max().max() <= 1.0

    def test_noisy_momentum_shape(self, sample_prices):
        sig = noisy_momentum_signal(
            sample_prices, signal_id=3, seed=42, lookback=20,
        )
        assert sig.scores.shape == sample_prices.shape

    def test_weak_synthetic_shape(self, sample_prices):
        sig = weak_synthetic_signal(
            sample_prices, signal_id=4, seed=42, snr=0.05, lookback=20,
        )
        assert sig.scores.shape == sample_prices.shape

    def test_metadata_tracking(self, sample_prices):
        sig = random_normal_signal(sample_prices, signal_id=7, seed=123)
        assert sig.metadata.signal_id == 7
        assert sig.metadata.seed == 123
        assert sig.metadata.signal_type == "random_normal"
        assert sig.metadata.generation_timestamp is not None


class TestReproducibility:
    def test_same_seed_same_output(self, sample_prices):
        sig1 = random_normal_signal(sample_prices, signal_id=0, seed=42)
        sig2 = random_normal_signal(sample_prices, signal_id=0, seed=42)
        pd.testing.assert_frame_equal(sig1.scores, sig2.scores)

    def test_different_seed_different_output(self, sample_prices):
        sig1 = random_normal_signal(sample_prices, signal_id=0, seed=42)
        sig2 = random_normal_signal(sample_prices, signal_id=0, seed=99)
        assert not sig1.scores.equals(sig2.scores)


class TestSignalFactory:
    def test_generate_correct_count(self, sample_prices):
        cfg = {
            "signals": {
                "num_strategies": 10,
                "base_seed": 42,
                "types": [
                    {"name": "random_normal", "weight": 0.5, "params": {}},
                    {"name": "random_uniform", "weight": 0.5, "params": {}},
                ],
            }
        }
        signals = generate_signals(sample_prices, cfg)
        assert len(signals) == 10

    def test_unique_signal_ids(self, sample_prices):
        cfg = {
            "signals": {
                "num_strategies": 20,
                "base_seed": 42,
                "types": [
                    {"name": "random_normal", "weight": 1.0, "params": {}},
                ],
            }
        }
        signals = generate_signals(sample_prices, cfg)
        ids = [s.signal_id for s in signals]
        assert len(set(ids)) == 20

    def test_registry_completeness(self):
        expected = {
            "random_normal", "random_uniform", "random_rank",
            "noisy_momentum", "noisy_meanreversion",
            "permuted_momentum", "permuted_shuffle",
            "weak_synthetic",
        }
        assert expected.issubset(set(SIGNAL_REGISTRY.keys()))
