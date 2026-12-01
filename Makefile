.PHONY: test eval data
test:
	python3 -m pytest -q
eval:
	python3 scripts/evaluate.py
data:
	python3 scripts/build_dataset.py
