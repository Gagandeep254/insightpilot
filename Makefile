.PHONY: install data test lint api ui eval docker

install:
	pip install -e ".[dev]"

data:
	insightpilot init-data

test:
	pytest -q

lint:
	ruff check .

api:
	uvicorn insightpilot.api:app --reload

ui:
	streamlit run app/streamlit_app.py

eval:
	python evals/run_evals.py

docker:
	docker compose up --build
