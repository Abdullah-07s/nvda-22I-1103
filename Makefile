VERSION  ?= nvda-make
C        ?= 0.01
DATA_TAG ?= data-v2

.PHONY: build up down logs test train

build:
	docker compose build

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	docker compose run --rm --no-deps -v ./data:/app/data:ro api python -m pytest -q

train:
	docker compose run --rm --no-deps api python -m src.cli train --data /data/nvda.csv --version $(VERSION) --C $(C) --data-tag $(DATA_TAG)