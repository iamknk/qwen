# Qwen2.5-3B default (fully open)
BASE_MODEL ?= Qwen/Qwen2.5-3B-Instruct
LORA_DIR  ?= outputs/checkpoints/qwen25-3b-lora

.PHONY: setup torch-cpu train infer-zero infer-few infer-cot eval config-eval doctor nuke-venv

# Quick environment doctor
doctor:
	@echo "python3: $$(command -v python3 || echo 'NOT FOUND')" ; \
	python3 -V || true ; \
	@echo ".venv/bin/python present? $$(test -x .venv/bin/python && echo YES || echo NO)" ; \
	@echo "Current shell venv: $$VIRTUAL_ENV"

# Safely create venv if missing, then install deps via venv's python/pip
setup:
	@test -x .venv/bin/python || python3 -m venv .venv ; \
	.venv/bin/python -m pip install --upgrade pip ; \
	.venv/bin/pip install -r requirements.txt

# Install CPU Torch wheel (macOS/CPU-only)
torch-cpu:
	.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

train:
	.venv/bin/python scripts/train_lora.py \
		--base_model $(BASE_MODEL) \
		--train_path data/annotations.jsonl \
		--val_path data/annotations.jsonl \
		--train_split 0.0:0.7 \
		--val_split 0.7:0.85 \
		--save_dir $(LORA_DIR)

infer-zero:
	.venv/bin/python scripts/infer.py \
		--base_model $(BASE_MODEL) \
		--lora_path $(LORA_DIR) \
		--data_path data/annotations.jsonl \
		--test_split 0.85:1.0 \
		--prompt_mode zero \
		--out_path outputs/predictions/test_zero.jsonl

infer-few:
	.venv/bin/python scripts/infer.py \
		--base_model $(BASE_MODEL) \
		--lora_path $(LORA_DIR) \
		--data_path data/annotations.jsonl \
		--test_split 0.85:1.0 \
		--prompt_mode few \
		--out_path outputs/predictions/test_few.jsonl

infer-cot:
	.venv/bin/python scripts/infer.py \
		--base_model $(BASE_MODEL) \
		--lora_path $(LORA_DIR) \
		--data_path data/annotations.jsonl \
		--test_split 0.85:1.0 \
		--prompt_mode cot \
		--out_path outputs/predictions/test_cot.jsonl

eval:
	.venv/bin/python scripts/eval.py \
		--gold_path data/annotations.jsonl \
		--pred_path outputs/predictions/test_zero.jsonl \
		--report_dir outputs/reports/zero

config-eval:
	.venv/bin/python scripts/eval.py --config config/eval_config.yaml

# Danger: remove the venv completely (use if it became corrupted)
nuke-venv:
	\trm -rf .venv