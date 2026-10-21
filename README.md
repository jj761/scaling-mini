# scaling-mini

Small character-level GPTs trained on CPU to measure scaling laws and compare them with Kaplan 2020, Hoffmann 2022 and Porian 2024. The build order is in `docs/IMPLEMENTATION_PLAN.md`.

## Setup (Windows, PowerShell)

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python tasks.py setup     # writes docs/ENV_<host>.txt
.venv\Scripts\python tasks.py test
```

On Linux or macOS, use `.venv/bin/python` instead.

The full reproduction recipe will be added at packaging (C20).
