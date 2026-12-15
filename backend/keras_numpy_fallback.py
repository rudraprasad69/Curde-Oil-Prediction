"""Pure-NumPy inference fallback for saved Keras Sequential LSTM/Dense models.

Used when TensorFlow native binaries cannot load (e.g. blocked by host
Application Control policy) so ``backend/app.py`` can still serve exact
predictions from ``crude_oil_lstm_model.keras`` without modifying the model.
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any, Dict, List

import h5py
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _apply_activation(x: np.ndarray, name: str) -> np.ndarray:
    act = (name or "linear").lower()
    if act == "linear":
        return x
    if act == "tanh":
        return np.tanh(x)
    if act == "sigmoid":
        return _sigmoid(x)
    if act == "relu":
        return np.maximum(0.0, x)
    raise ValueError(f"Unsupported activation in NumPy fallback: {name!r}")


class _LSTMLayer:
    """NumPy implementation of Keras ``LSTM`` layer."""

    def __init__(
        self,
        kernel: np.ndarray,
        recurrent_kernel: np.ndarray,
        bias: np.ndarray | None,
        return_sequences: bool,
        activation: str,
        recurrent_activation: str,
    ) -> None:
        self.kernel = kernel.astype(np.float32, copy=False)
        self.recurrent_kernel = recurrent_kernel.astype(np.float32, copy=False)
        self.bias = bias.astype(np.float32, copy=False) if bias is not None else None
        self.return_sequences = return_sequences
        self.activation = activation
        self.recurrent_activation = recurrent_activation
        self.units = self.recurrent_kernel.shape[0]

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        batch_size, time_steps, _ = inputs.shape
        h = np.zeros((batch_size, self.units), dtype=np.float32)
        c = np.zeros((batch_size, self.units), dtype=np.float32)

        # Precompute input projections across all timesteps at once.
        x_proj = inputs @ self.kernel
        if self.bias is not None:
            x_proj = x_proj + self.bias

        outputs = np.empty((batch_size, time_steps, self.units), dtype=np.float32) if self.return_sequences else None

        for t in range(time_steps):
            z = x_proj[:, t, :] + h @ self.recurrent_kernel
            zi, zf, zc, zo = np.split(z, 4, axis=-1)
            i = _apply_activation(zi, self.recurrent_activation)
            f = _apply_activation(zf, self.recurrent_activation)
            g = _apply_activation(zc, self.activation)
            o = _apply_activation(zo, self.recurrent_activation)
            c = f * c + i * g
            h = o * _apply_activation(c, self.activation)
            if outputs is not None:
                outputs[:, t, :] = h

        return outputs if outputs is not None else h


class _DenseLayer:
    """NumPy implementation of Keras ``Dense`` layer."""

    def __init__(
        self,
        kernel: np.ndarray,
        bias: np.ndarray | None,
        activation: str,
    ) -> None:
        self.kernel = kernel.astype(np.float32, copy=False)
        self.bias = bias.astype(np.float32, copy=False) if bias is not None else None
        self.activation = activation

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        out = inputs @ self.kernel
        if self.bias is not None:
            out = out + self.bias
        return _apply_activation(out, self.activation)


class KerasNumpyModel:
    """Minimal ``.predict`` wrapper executing a Keras Sequential model in NumPy."""

    def __init__(self, layers: List[Any]) -> None:
        self.layers = layers

    def predict(self, inputs: np.ndarray, verbose: int = 0) -> np.ndarray:
        del verbose
        x = np.asarray(inputs, dtype=np.float32)
        for layer in self.layers:
            x = layer(x)
        return x


def load_keras_numpy_model(model_path: str) -> KerasNumpyModel:
    """Load a ``.keras`` archive into a pure-NumPy inference model."""
    with zipfile.ZipFile(model_path, "r") as archive:
        config: Dict[str, Any] = json.loads(archive.read("config.json").decode("utf-8"))
        weights_bytes = archive.read("model.weights.h5")

    layers: List[Any] = []
    with h5py.File(io.BytesIO(weights_bytes), "r") as h5f:
        layers_group = h5f["layers"]
        for layer_spec in config.get("config", {}).get("layers", []):
            class_name = layer_spec.get("class_name")
            cfg = layer_spec.get("config", {})
            name = cfg.get("name")

            if class_name == "InputLayer":
                continue

            if class_name == "LSTM":
                if cfg.get("go_backwards") or cfg.get("stateful"):
                    raise ValueError(f"Unsupported LSTM flags in {name!r}")
                cell_vars = layers_group[name]["cell"]["vars"]
                kernel = cell_vars["0"][()]
                recurrent_kernel = cell_vars["1"][()]
                bias = cell_vars["2"][()] if cfg.get("use_bias", True) and "2" in cell_vars else None
                layers.append(
                    _LSTMLayer(
                        kernel=kernel,
                        recurrent_kernel=recurrent_kernel,
                        bias=bias,
                        return_sequences=bool(cfg.get("return_sequences", False)),
                        activation=cfg.get("activation", "tanh"),
                        recurrent_activation=cfg.get("recurrent_activation", "sigmoid"),
                    )
                )
            elif class_name == "Dense":
                dense_vars = layers_group[name]["vars"]
                kernel = dense_vars["0"][()]
                bias = dense_vars["1"][()] if cfg.get("use_bias", True) and "1" in dense_vars else None
                layers.append(
                    _DenseLayer(
                        kernel=kernel,
                        bias=bias,
                        activation=cfg.get("activation", "linear"),
                    )
                )
            else:
                raise ValueError(f"Unsupported layer type in NumPy fallback: {class_name!r}")

    return KerasNumpyModel(layers)
