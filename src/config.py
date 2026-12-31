"""All settings in one place. Defaults follow Hundman et al. (2018), the Telemanom paper."""
from dataclasses import dataclass


@dataclass
class Config:
    # data
    data_dir: str = "data"                 # holds train/, test/ and labeled_anomalies.csv
    window: int = 250                      # l_s: how many past timesteps the LSTM sees
    # model
    lstm_units: tuple = (80, 80)
    dropout: float = 0.3
    epochs: int = 35
    batch_size: int = 64
    patience: int = 10                     # early stopping
    val_split: float = 0.2
    # error smoothing and threshold
    smoothing_frac: float = 0.05           # EWMA span = 5% of the error series (Telemanom used batch-based span)
    z_range: tuple = (2.0, 10.0, 0.5)      # thresholds tried: mean + z * std
    prune_p: float = 0.13                  # min relative drop between flagged sequences to keep the smaller one
    error_buffer: int = 100                # flagged points closer than this are merged into one sequence,
                                           # and this margin around a sequence is not used as 'normal' when pruning
    seed: int = 42
