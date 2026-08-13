"""Quick demo: run SignalDoctor on a synthetic bearing signal.

Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / OPENAI_MODEL) first —
see the .env.example at the repo root.
"""
from signal_doctor import run_diagnosis, synthetic_bearing_signal

if __name__ == "__main__":
    fs = 12000
    x, _t = synthetic_bearing_signal(fs=fs, seconds=1.0, fault_freq=107.0)
    print("Running SignalDoctor on a synthetic 1-second bearing signal ...")
    report = run_diagnosis(x, fs=fs)
    print("\n=== DIAGNOSIS REPORT ===\n")
    print(report)
