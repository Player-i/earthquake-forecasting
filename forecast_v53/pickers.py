"""The detectors receive only an array of waveform windows."""
import json

import numpy as np
from scipy.signal import find_peaks

from .archive import WEIGHTS, check_weights
from .experiment import band


def neural_picker(folder):
    import torch
    from seisbench.models import PhaseNet

    for filename in WEIGHTS:
        check_weights(folder / filename)
    cfg = json.loads((folder / "instance.json.v2").read_text())
    model = PhaseNet(**cfg["model_args"])
    model.load_state_dict(torch.load(folder / "instance.pt.v2", map_location="cpu", weights_only=True))
    model.eval()
    col = model.labels.index("P")
    threshold = cfg["default_args"]["P_threshold"]
    left, right = cfg["default_args"]["blinding"]

    @torch.inference_mode()
    def pick(windows):
        x = torch.as_tensor(windows, dtype=torch.float32)
        prob = model(model.annotate_batch_pre(x, {}))[:, col].numpy()
        if not np.isfinite(prob).all():
            raise ValueError("Invalid PhaseNet prediction")
        return [find_peaks(y[left:-right], height=threshold, distance=50)[0] + left for y in prob]

    return pick


def trigger_picker(windows):
    from obspy.signal.trigger import recursive_sta_lta, trigger_onset

    candidates = []
    for y in band(windows[:, 0, :]):
        onsets = trigger_onset(recursive_sta_lta(y, 25, 600), 4., 1.5)
        candidates.append(np.asarray(onsets, dtype=int).reshape(-1, 2)[:, 0])
    return candidates


def masks(candidates, arrivals, n_levels):
    """Encode three site matches as bits. Candidate extraction precedes matching."""
    if len(candidates) != len(arrivals) * n_levels:
        raise ValueError("Wrong number of picker outputs")
    matched = [np.any(np.abs(t - p) <= 50)
               for t, p in zip(candidates, np.repeat(arrivals, n_levels))]
    return np.array([1, 2, 4]) @ np.array(matched).reshape(3, n_levels)
