# Windows environment diagnosis from the supplied terminal transcript

## What the log actually establishes

- The editable package installation completed.
- Python was 3.13 and the installed NumPy/SciPy packages included native compiled extensions.
- `pytest` repeatedly emitted `Windows fatal exception: access violation` during NumPy/SciPy import and a Windows WMI/platform query. That is a native-process crash, not an ordinary pytest assertion failure.
- The run eventually reported `18 passed, 1 skipped in 3.47s`; the skipped test explicitly says `torch` was unavailable. The same transcript then starts installing the `.[ml]` extra, but does not show a subsequent clean test run after that installation.
- Therefore this log does **not** verify a clean test pass; nor does it prove the precise root cause of the access violation.

## Reproduction and recovery protocol

1. Preserve the old `.venv` until the version details and transcript are saved. Do not diagnose this by repeatedly changing packages in the same environment.
2. Install Python 3.12 x64 and create a fresh virtual environment.
3. Upgrade pip/build tooling and install `.[dev]` using this repository's conservative supported dependency ranges.
4. Run imports separately (`python -c "import numpy; print(numpy.__version__)"`, then the equivalent for SciPy) before invoking pytest. If either process still crashes, capture `python -m pip freeze`, `python -m pip check`, `python -VV`, `where python`, and the full native-crash output.
5. Run `python -m pytest -q`; record the exact summary and skipped tests. Then install `.[ml]`, verify `import torch`, and rerun the tests. A test skip before the optional dependency is installed is expected but is not a full acceptance pass.
6. Run CI on Windows and Linux. Add Python 3.13 back to the supported matrix only after its native scientific stack imports and all tests pass without fatal errors.

## Why the package baseline is conservative

The traceback points into compiled numerical extensions and Windows platform information collection. It does not point to a failed assertion in PHANTOM code. Version bounds and Python 3.12 are a reproducibility guardrail, not a claim that Python 3.13 or a particular NumPy release is inherently broken. If the clean 3.12 environment also crashes, investigate installation corruption, conflicting DLLs, PATH/PYTHONPATH contamination, antivirus interference or a reproducible upstream bug.
