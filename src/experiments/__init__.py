"""Experiment runner — batch execution and IS/OOS splits."""

from src.experiments.runner import (
    run_experiment,
    results_to_dataframe,
    run_in_sample_out_of_sample,
)

__all__ = [
    "run_experiment",
    "results_to_dataframe",
    "run_in_sample_out_of_sample",
]
