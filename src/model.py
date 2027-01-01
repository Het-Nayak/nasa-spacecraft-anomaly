"""One LSTM per channel that predicts the next `n_predictions` sensor values from the last `window` steps."""
import numpy as np
from tensorflow import keras

from .config import Config


def build_model(n_features: int, cfg: Config) -> keras.Model:
    model = keras.Sequential([keras.Input(shape=(cfg.window, n_features))])
    for i, units in enumerate(cfg.lstm_units):
        last = i == len(cfg.lstm_units) - 1
        model.add(keras.layers.LSTM(units, return_sequences=not last))
        model.add(keras.layers.Dropout(cfg.dropout))
    model.add(keras.layers.Dense(cfg.n_predictions))
    model.compile(optimizer="adam", loss="mse")
    return model


def train_model(X: np.ndarray, Y: np.ndarray, cfg: Config, verbose: int = 0):
    """Returns (model, epochs trained)."""
    keras.utils.set_random_seed(cfg.seed)     # tf.random.set_seed alone leaves Keras 3's initial weights unseeded
    model = build_model(X.shape[-1], cfg)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, min_delta=cfg.min_delta,
                                         restore_best_weights=True)
    # validation_split takes the LAST 20% of the windows, so validation is later in time than training
    history = model.fit(X, Y, epochs=cfg.epochs, batch_size=cfg.batch_size,
              validation_split=cfg.val_split, callbacks=[stop], verbose=verbose, shuffle=True)
    return model, len(history.epoch)


def predict(model: keras.Model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Returns shape (n_windows, n_predictions)."""
    return model.predict(X, batch_size=batch_size, verbose=0)
