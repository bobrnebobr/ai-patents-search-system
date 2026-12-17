.DEFAULT_GOAL := help

UV ?= uv
COMPOSE ?= docker compose

SPECTER3_REVISION := 8a5075f072373099637dddf69e66e4d9c1ab5e16
ETTIN_REVISION := b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd
SEARCH_MODEL_FILES := config.json config_sentence_transformers.json modules.json \
	sentence_bert_config.json tokenizer.json tokenizer_config.json model.safetensors 1_Pooling/config.json

.PHONY: help install run worker test test-integration lint format pre-commit-install pre-commit check \
	postgres-up up down logs compose-check scale-worker search-models

help: ## Показать доступные команды
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Установить зависимости из lock-файла
	$(UV) sync --frozen

search-models: ## Загрузить закреплённые веса и конфиги моделей английского поиска
	$(UV) run --frozen --only-group inference hf download allenai/specter3-small $(SEARCH_MODEL_FILES) \
		--revision $(SPECTER3_REVISION) --local-dir data/models/specter3-small-$(SPECTER3_REVISION)
	$(UV) run --frozen --only-group inference hf download cross-encoder/ettin-reranker-32m-v1 \
		$(SEARCH_MODEL_FILES) 2_Dense/config.json 2_Dense/model.safetensors \
		3_LayerNorm/config.json 3_LayerNorm/model.safetensors 4_Dense/config.json 4_Dense/model.safetensors \
		--revision $(ETTIN_REVISION) --local-dir data/models/ettin-$(ETTIN_REVISION)

run: ## Запустить приложение локально с hot reload
	$(UV) run uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload --no-access-log

worker: ## Запустить FastStream worker
	$(UV) run faststream run src.worker:app

scale-worker: ## Запустить два экземпляра worker
	$(COMPOSE) up -d --scale worker=2 worker

test: ## Запустить все тесты
	$(UV) run pytest

test-integration: ## Запустить интеграционные тесты (требуется Docker)
	$(UV) run pytest -m integration

lint: ## Проверить линтером и форматтером
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Исправить lint-ошибки и отформатировать код
	$(UV) run ruff check . --fix
	$(UV) run ruff format .

pre-commit-install: ## Установить Git pre-commit hook
	$(UV) run pre-commit install

pre-commit: ## Запустить все pre-commit hooks
	$(UV) run pre-commit run --all-files

compose-check: ## Проверить конфигурацию Docker Compose
	$(COMPOSE) config -q

check: lint test compose-check ## Запустить основные проверки проекта

postgres-up: ## Запустить только PostgreSQL
	$(COMPOSE) up -d postgres

up: ## Собрать и запустить приложение с PostgreSQL
	$(COMPOSE) up --build

down: ## Остановить контейнеры
	$(COMPOSE) down

logs: ## Следить за логами приложения
	$(COMPOSE) logs -f app
