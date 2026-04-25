"""Signal generation framework — random, noisy, permutation, and weak-synthetic."""

from src.signals.base import Signal, SignalMetadata
from src.signals.factory import generate_signals
from src.signals.generators import SIGNAL_REGISTRY

__all__ = ["Signal", "SignalMetadata", "generate_signals", "SIGNAL_REGISTRY"]
