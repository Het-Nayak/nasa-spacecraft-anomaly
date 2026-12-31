"""All settings in one place.

Every value below is taken from Telemanom's published config.yaml / errors.py, not tuned here.
Keep it that way: picking values because they score better on the test labels inflates the result.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # data
    data_dir: str = "data"          # holds train/, test/ and labeled_anomalies.csv
    window: int = 250               # l_s: how many past timesteps the LSTM sees
    n_predictions: int = 10         # the LSTM is trained to predict the next 10 values
    aggregate: str = "first"        # which prediction to score: "first" = 1 step ahead (Telemanom's default),
                                    # "mean" = average of all predictions made for that timestep
    # model
    lstm_units: tuple = (80, 80)
    dropout: float = 0.3
    epochs: int = 35
    batch_size: int = 64
    patience: int = 10              # early stopping
    min_delta: float = 0.0003
    val_split: float = 0.2
    # threshold: errors are processed in batches of 70, each judged against the last 30 batches (2100 errors)
    error_batch: int = 70
    error_batches: int = 30
    smoothing_perc: float = 0.05    # EWMA span = 5% of those 2100 errors = 105
    z_min: float = 2.5              # thresholds tried: mean + z * std, z = 2.5, 3.0, ... 11.5
    z_max: float = 12.0
    z_step: float = 0.5
    error_buffer: int = 100         # flags are widened by this much on both sides, which also merges neighbours
    prune_p: float = 0.13           # min relative drop between flagged sequences to keep the larger ones
    min_error: float = 0.05         # ignore errors below 5% of the signal's range
    seed: int = 42
