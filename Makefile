.PHONY: api web test baseline export benchmark docker-up docker-down

api:
	uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

web:
	npm run dev

test:
	pytest -v

baseline:
	python -m ml.analyze_baseline

export:
	python -m ml.export --int8

benchmark:
	python -m ml.benchmark --device cpu

docker-up:
	docker compose up --build

docker-down:
	docker compose down
