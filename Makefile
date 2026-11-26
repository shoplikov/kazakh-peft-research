.PHONY: test audit probe smoke lrpick m1 r1 s1 summary
PY = .venv/bin/python -I
test:
	$(PY) -m unittest discover -s tests -v
audit:
	$(PY) scripts/audit_jsonl.py --train data/examples/train.jsonl --val data/examples/val.jsonl
probe:            # P1-A1 tokenizer fertility (CPU)
	$(PY) scripts/tokenizer_probe.py
smoke:            # 6-step training smoke per size (GPU, AWS)
	$(PY) scripts/train_sft.py --config configs/p1_lora.yaml --model 0.6b --max-steps 6 --tag smoke --out-root results/smoke
lrpick m1 r1 s1:  # grid phases (GPU, AWS); SHARD=i/n to split a phase across instances
	$(PY) scripts/run_queue.py $@ --shard $(or $(SHARD),0/1)
summary:
	$(PY) scripts/compare_runs.py
