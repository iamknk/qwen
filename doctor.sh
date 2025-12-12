#!/usr/bin/env bash
set -euo pipefail
echo "python3: $(command -v python3 || echo 'NOT FOUND')"
python3 -V || true
if [[ -x .venv/bin/python ]]; then echo ".venv/bin/python present? YES"; else echo ".venv/bin/python present? NO"; fi
echo "Current shell venv: ${VIRTUAL_ENV:-}"
