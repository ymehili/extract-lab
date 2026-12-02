# extractlab

Work in progress: a small standalone lab for model extraction (distillation) attacks and API-side defenses.

## Setup

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Planned modules

- `data.py`: dataset loading and victim/pool/test splits
- `models.py`: victim MLP, student CNN and training helpers
- `api.py`: budgeted black-box prediction API
- `selection.py`: query selection strategies
- `defenses.py`: output-perturbation defenses
- `attacks.py`: hard-label, soft-label and self-training attacks
- `metrics.py`: fidelity and utility metrics
