# SignalDoctor

An LLM-powered agent that diagnoses rotating-machinery faults from a raw vibration
signal — combining classic signal processing (FFT, Hilbert envelope, band-pass) with
an LLM agent that **plans the analysis, calls the signal tools, and writes a structured,
human-readable diagnosis report**.

Most fault-diagnosis pipelines stop at a classification score. SignalDoctor goes one
step further: the agent *reasons* over the signal the way a domain engineer would —
it inspects the time domain, computes frequency/envelope features, and explains *what*
fault it sees and *why*, with the numbers to back it up.

## What it demonstrates

1. **Agent engineering** — LLM function-calling / tool orchestration (plan → act → report).
2. **Signal processing** — FFT, Hilbert envelope spectrum, band-pass filtering, crest factor.
3. **Explainable diagnosis** — natural-language reporting layered on numeric features.

## Features

- Tool-calling agent loop with a bounded step budget.
- Signal tools: time-domain stats, band-pass filter, FFT peaks, envelope-spectrum peaks.
- Synthetic bearing-signal generator for a zero-download demo.
- OpenAI **Responses API** agent loop; provider-agnostic via environment variables (`OPENAI_BASE_URL`).

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill OPENAI_API_KEY (+ OPENAI_BASE_URL)
python examples/run_demo.py
```

The demo generates a 1-second synthetic bearing signal (12 kHz) and has the agent
diagnose it. To use the public CWRU bearing dataset instead, load a `.csv`/`.mat` file
into a 1-D array and call `run_diagnosis(x, fs=12000)`.

## Notes on the endpoint

The agent speaks the OpenAI **Responses API** (`/v1/responses`), not chat completions.
The default model is `gpt-5.5` (override via `OPENAI_MODEL`). Some relays — including
packyapi — reject `previous_response_id`, so `agent.py` rebuilds the conversation
history and resends it in `input` on each turn; this works on those relays too.

## Project layout

```
signal_doctor/
  tools.py    # signal-processing tools + their function-calling schemas
  agent.py    # LLM agent loop
examples/
  run_demo.py # synthetic-signal demo
```

## Roadmap

- [ ] Web UI (FastAPI + Streamlit) to upload a signal and view the report
- [ ] RAG over maintenance manuals for repair recommendations
- [ ] Multi-channel and spectral (THz) signal support
