PY = .venv/bin/python

.PHONY: ingest validate quality refresh app test

ingest:
	$(PY) -m src.data.run_all

validate:
	$(PY) -m src.data.validate

quality:
	$(PY) -m src.data.run_all --only quality

refresh:
	$(PY) refresh_data.py

app:
	.venv/bin/streamlit run app/Home.py

test:
	.venv/bin/pytest tests/ -q
