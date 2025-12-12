#!/usr/bin/env bash
set -euo pipefail

echo "--- Starting a fresh and clean environment setup ---"

echo "▶️  Step 1: Removing old virtual environment..."
rm -rf .venv

echo "▶️  Step 2: Forcefully clearing the pip cache..."
# This is the most critical step to solve the version issue.
python3 -m pip cache purge

echo "▶️  Step 3: Creating a new .venv..."
python3 -m venv .venv

# Activate the new environment
source .venv/bin/activate

echo "▶️  Step 4: Upgrading pip to the latest version..."
pip install --upgrade pip

echo "▶️  Step 5: Installing all packages from requirements.txt without using the cache..."
# This will now install the correct, pinned version of PyTorch.
pip install --no-cache-dir -r requirements.txt

echo "✅ Setup is complete! Your environment now has the correct packages."
echo "You can now run your training script: ./train.sh"

