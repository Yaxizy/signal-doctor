"""Signal-processing tools and their LLM function-calling schemas."""
from __future__ import annotations

import numpy as np
from scipy import signal as sp
from scipy.fft import fft, fftfreq


def _as_array(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.ndim != 1:
        raise ValueError("expected a 1-D signal")
    return a


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(_as_array(x)))))


def crest_factor(x) -> float:
    a = _as_array(x)
    r = rms(a)
    return float(np.max(np.abs(a)) / r) if r > 0 else float("inf")


def bandpass(x, fs, low, high, order=4):
    """Butterworth band-pass filter (low/high in Hz)."""
    sos = sp.butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sp.sosfilt(sos, _as_array(x))


def fft_peaks(x, fs, n=5):
    """Top-n magnitude-spectrum peaks as [(Hz, amplitude), ...]."""
    a = _as_array(x)
    X = np.abs(fft(a))[: len(a) // 2]
    f = fftfreq(len(a), 1.0 / fs)[: len(a) // 2]
    idx = np.argsort(X)[::-1][:n]
    return [(round(float(f[i]), 3), round(float(X[i]), 3)) for i in idx]


def envelope_spectrum(x, fs, n=5):
    """Top-n Hilbert-envelope-spectrum peaks (reveals bearing fault frequencies)."""
    a = _as_array(x)
    env = np.abs(sp.hilbert(a))
    env = env - np.mean(env)
    E = np.abs(fft(env))[: len(env) // 2]
    f = fftfreq(len(env), 1.0 / fs)[: len(env) // 2]
    idx = np.argsort(E)[::-1][:n]
    return [(round(float(f[i]), 3), round(float(E[i]), 3)) for i in idx]


def synthetic_bearing_signal(fs=12000, seconds=1.0, fault_freq=107.0,
                             carrier=1200.0, noise=0.05, seed=0):
    """Synthetic bearing signal: carrier with AM sidebands at +/- fault_freq."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    x = (1 + 0.6 * np.sin(2 * np.pi * fault_freq * t)) * np.sin(2 * np.pi * carrier * t)
    x += noise * rng.standard_normal(len(t))
    return x, t


class SignalContext:
    """Holds the working signal; exposes the tool methods the agent can call."""

    def __init__(self, x, fs):
        self.x = _as_array(x)
        self.fs = fs

    def signal_stats(self):
        a = self.x
        return {
            "length": int(len(a)),
            "sampling_rate_hz": self.fs,
            "rms": rms(a),
            "crest_factor": crest_factor(a),
            "peak": round(float(np.max(np.abs(a))), 4),
        }

    def bandpass(self, low: float, high: float, order: int = 4):
        self.x = bandpass(self.x, self.fs, low, high, order)
        return {"bandpassed_hz": [low, high], "rms_after": rms(self.x)}

    def fft_peaks(self, n: int = 5):
        return {"peaks_hz_amp": fft_peaks(self.x, self.fs, n)}

    def envelope_spectrum(self, n: int = 5):
        return {"envelope_peaks_hz_amp": envelope_spectrum(self.x, self.fs, n)}


TOOLS = [
    {
        "type": "function",
        "name": "signal_stats",
        "description": "Time-domain statistics of the signal (RMS, crest factor, peak).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "bandpass",
        "description": "Band-pass filter the signal to [low, high] Hz.",
        "parameters": {
            "type": "object",
            "properties": {
                "low": {"type": "number"},
                "high": {"type": "number"},
                "order": {"type": "integer"},
            },
            "required": ["low", "high"],
        },
    },
    {
        "type": "function",
        "name": "fft_peaks",
        "description": "Top-n peaks of the magnitude spectrum.",
        "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}},
    },
    {
        "type": "function",
        "name": "envelope_spectrum",
        "description": "Top-n peaks of the Hilbert envelope spectrum (bearing fault frequencies).",
        "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}},
    },
]


def call_tool(ctx: SignalContext, name: str, args: dict):
    return getattr(ctx, name)(**args)
