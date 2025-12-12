# Create a more robust Makefile that:

# - Doesn't require activation

# - Creates the venv only if missing

# - Gives helpful diagnostics if python3 is missing

# - Works even if the user is already inside another venv

import os, textwrap, zipfile

safe2_path = "/mnt/data/Makefile_venv_guard"
content = textwrap.dedent("""\

# Qwen2.5-3B default (fully open)

BASE_MODEL ?= Qwen/Qwen2.5-3B-Instruct
LORA_DIR ?= outputs/checkpoints/qwen25-3b-lora

.PHONY: setup torch-cpu train infer-zero infer-few infer-cot eval config-eval doctor nuke-venv

# qwen — Simple README

Small collection of scripts and configs for training and evaluating LoRA adapters with Qwen models.

Quick start

- Requirements: Python 3.8+ and Git
- Create a virtual environment and install deps:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

- Common tasks (via `Makefile`):
  - `make setup` — create venv and install dependencies
  - `make train` — run `scripts/train_lora.py`
  - `make infer-zero` / `make infer-few` / `make infer-cot` — run inference scripts
  - `make eval` — evaluate predictions

Repository layout

- `scripts/` — training, inference, evaluation scripts
- `data/` — datasets and annotations
- `outputs/` — checkpoints, predictions, and reports
- `config/` — configuration files

Notes

- This README is intentionally minimal. See the scripts and `config/` for details.

If you want, I can also commit this change and run tests or add a short usage example.
\t\t--test_split 0.85:1.0 \\\
