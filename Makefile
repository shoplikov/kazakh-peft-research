.PHONY: test audit probe smoke
test:
	python -m unittest discover -s tests -v
audit:
	python scripts/audit_jsonl.py --train data/examples/train.jsonl --val data/examples/val.jsonl
probe:
	python scripts/tokenizer_probe.py --models Qwen/Qwen3-0.6B Qwen/Qwen3-4B-Instruct-2507
smoke:
	python scripts/train_sft.py --config configs/sft_smoke.yaml
