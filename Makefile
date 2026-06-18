.PHONY: all up down build logs backend frontend db

all: up

up:
	docker-compose up -d

down:
	docker-compose down

build:
	docker-compose build

logs:
	docker-compose logs -f

backend:
	docker-compose logs -f backend

frontend:
	docker-compose logs -f frontend

db:
	docker-compose exec postgres psql -U ai_quant -d ai_quant

redis:
	docker-compose exec redis redis-cli

seed:
	docker-compose exec backend python -m app.scripts.seed_data

backtest:
	docker-compose exec backend python -m app.scripts.run_backtest

.PHONY: test-backend test-frontend
test-backend:
	docker-compose exec backend pytest

test-frontend:
	docker-compose exec frontend npm test
