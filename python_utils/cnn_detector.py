"""
CNN Presence Detector — Adapter for running pre-trained CSINet on live CSI data.

Accumulates a rolling buffer of CSI amplitude frames, builds a spectrogram,
normalizes it to match the Zenodo training distribution, and runs inference
through the CSINet CNN model.

The model expects (1, 1, 52, 400) tensors: 52 subcarriers x 400 time steps.
Live CSI provides 54 active subcarriers at ~20 pkt/s, so:
  - Edge trimming: 54 → 52 (drop noisiest edge subcarriers)
  - Rolling window: 400-frame deque fills in ~20 seconds at 20 pkt/s
  - Normalization: per-spectrogram min-max to [0,1], then z-score with dataset stats
"""

import collections
import os
import sys
import time

import numpy as np
import torch

# Import the model class from train_model.py (same directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_model import CSINet


class CNNPresenceDetector:
    """CNN-based presence detection using pre-trained CSINet model."""

    MODEL_SUBCARRIERS = 52
    MODEL_TIME_STEPS = 400
    DS_MEAN = 0.5772135034464164
    DS_STD = 0.16061131829194228

    def __init__(self, model_path, inference_interval=1.0, device=None):
        """
        Args:
            model_path: Path to saved CSINet weights (.pt file)
            inference_interval: Minimum seconds between inference runs
            device: torch device (auto-detected if None)
        """
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self._device = device

        self._model = CSINet(n_classes=2).to(self._device)
        self._model.load_state_dict(
            torch.load(model_path, map_location=self._device, weights_only=True)
        )
        self._model.eval()

        self._buffer = collections.deque(maxlen=self.MODEL_TIME_STEPS)
        self._inference_interval = inference_interval
        self._last_inference_time = 0.0
        self._last_result = None

        print(f"[CNN] Loaded model from {model_path} on {self._device}")
        print(f"[CNN] Buffer size: {self.MODEL_TIME_STEPS} frames, "
              f"inference interval: {inference_interval}s")

    def add_frame(self, active_amplitudes):
        """Append a single frame of active subcarrier amplitudes to the rolling buffer.

        Args:
            active_amplitudes: numpy array of 54 active subcarrier amplitudes
                               (from get_active_subcarriers())
        """
        self._buffer.append(active_amplitudes.copy())

    def ready(self):
        """Return True when the buffer has enough frames for inference."""
        return len(self._buffer) >= self.MODEL_TIME_STEPS

    def buffer_fill_ratio(self):
        """Return fraction of buffer filled (0.0 to 1.0)."""
        return len(self._buffer) / self.MODEL_TIME_STEPS

    def _build_spectrogram(self):
        """Stack buffer into (52, 400) spectrogram array.

        Transposes from (frames, subcarriers) to (subcarriers, frames),
        then trims edge subcarriers from 54 to 52.
        """
        # Stack: (400, 54)
        data = np.array(self._buffer, dtype=np.float32)
        # Transpose: (54, 400)
        spec = data.T
        # Trim edges: (52, 400) — drop first and last subcarrier
        spec = spec[1:53, :]
        return spec

    def _normalize_spectrogram(self, spec):
        """Normalize spectrogram to match training distribution.

        Step 1: Per-spectrogram min-max to [0, 1] (replicates Zenodo PNG creation)
        Step 2: Z-score with dataset statistics
        """
        vmin, vmax = spec.min(), spec.max()
        if vmax - vmin > 1e-8:
            spec = (spec - vmin) / (vmax - vmin)
        else:
            spec = np.full_like(spec, 0.5)

        spec = (spec - self.DS_MEAN) / self.DS_STD
        return spec

    @torch.no_grad()
    def infer(self):
        """Run CNN inference if buffer is ready and enough time has passed.

        Returns:
            dict with 'detected', 'confidence', 'present_prob' keys,
            or None if buffer is not yet full.
            Returns cached result if called before inference_interval elapses.
        """
        if not self.ready():
            return None

        now = time.time()
        if now - self._last_inference_time < self._inference_interval:
            return self._last_result

        spec = self._build_spectrogram()
        spec = self._normalize_spectrogram(spec)

        tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).to(self._device)
        logits = self._model(tensor)
        probs = torch.softmax(logits, dim=1)

        pred_class = logits.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
        present_prob = probs[0, 1].item()

        self._last_inference_time = now
        self._last_result = {
            'detected': pred_class == 1,
            'confidence': confidence,
            'present_prob': present_prob,
        }
        return self._last_result

    def reset(self):
        """Clear buffer and cached result."""
        self._buffer.clear()
        self._last_result = None
        self._last_inference_time = 0.0
