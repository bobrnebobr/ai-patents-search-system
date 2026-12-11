# AI Patent Radar

Асинхронный HTTP-сервис для проекта поиска и анализа патентов. На текущем этапе сервис
предоставляет инфраструктурные endpoints для проверки работоспособности приложения,
версии сборки и состояния PostgreSQL.

## Стек

- Python 3.12
- Litestar и Uvicorn
- PostgreSQL и asyncpg
- Pydantic Settings
- Loguru
- uv
- pytest и pytest-cov
- Ruff
- pre-commit
- Docker и Docker Compose
- GitHub Actions и GitHub Container Registry

## Структура проекта

```text
.
├── .github/workflows/cicd.yml  # CI/CD pipeline
├── src/
│   ├── api/                    # HTTP endpoints
│   ├── services/               # Проверка внешних компонентов
│   ├── app.py                  # Сборка Litestar-приложения
│   ├── config.py               # Настройки из переменных окружения
│   ├── logging_config.py       # Конфигурация логирования
│   └── schemas.py              # Схемы ответов
├── tests/                      # Тесты API
├── Dockerfile
├── Makefile                    # Короткие команды разработки
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

API-слой отвечает за HTTP-интерфейс, а обращения к внешним компонентам вынесены в
сервисный слой. Обработчики и PostgreSQL-драйвер работают асинхронно и не блокируют
event loop во время сетевого ожидания.

## Требования

Для локальной разработки нужны:

- Python 3.12;
- [uv](https://docs.astral.sh/uv/);
- Docker с Docker Compose — для PostgreSQL и контейнерного запуска.

## Установка

Установить production- и dev-зависимости из lock-файла:

```bash
uv sync --frozen
```

Основные команды собраны в `Makefile`. Посмотреть полный список:

```bash
make help
```

Например, `make run` запускает приложение, `make test` — тесты, `make lint` — проверки
Ruff, а `make up` — приложение и PostgreSQL через Docker Compose.

Настройки читаются из переменных окружения и необязательного файла `.env`. Доступные
переменные перечислены в `.env.example`:

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `APP_VERSION` | Версия приложения | `0.1.0` |
| `APP_COMMIT_SHA` | SHA коммита сборки | `local` |
| `DATABASE_URL` | Строка подключения к PostgreSQL | локальная PostgreSQL |
| `LOG_LEVEL` | Уровень логирования | `INFO` |

## Запуск через Docker Compose

Запустить приложение вместе с PostgreSQL:

```bash
docker compose up --build
```

После запуска доступны:

- API: <http://localhost:8000>;
- PostgreSQL с хоста: `localhost:5432`;
- PostgreSQL внутри Compose-сети: `postgres:5432`.

Посмотреть логи:

```bash
docker compose logs -f app
```

Остановить сервисы:

```bash
docker compose down
```

Данные PostgreSQL сохраняются в именованном volume `postgres-data`. Чтобы вместе с
контейнерами удалить и локальные данные БД, можно явно выполнить:

```bash
docker compose down --volumes
```

## Локальный запуск

Поднять только PostgreSQL:

```bash
docker compose up -d postgres
```

При таком запуске база доступна на порту `5432`, поэтому перед запуском приложения нужно
задать строку подключения:

```bash
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ai_patent_search
uv run uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload --no-access-log
```

## Пробная выгрузка EPO OPS

Указать OAuth-данные приложения EPO через переменные окружения:

```bash
export EPO_OPS_CONSUMER_KEY="..."
export EPO_OPS_CONSUMER_SECRET="..."
```

Скачать десять свежих патентов из AI-класса `G06N`:

```bash
uv run python scripts/sample_epo_ops.py
```

Скрипт сохраняет исходный ответ в `data/samples/epo_ops/sample.xml`, а кратко
разобранные записи — в `data/samples/epo_ops/sample.jsonl`. Запрос можно заменить
любой строкой на языке OPS CQL:

```bash
uv run python scripts/sample_epo_ops.py \
  --query 'pn=RU* and cpc=G06N and pd within "20200101 20261231"' \
  --limit 20
```

Для большой возобновляемой выгрузки всех тематик только в исходном XML:

```bash
uv run python scripts/download_epo_ops_xml.py --target-gib 1
```

Файлы сохраняются по датам публикации в `data/raw/epo/`. Рядом создаётся
`manifest.json` с диапазонами выдачи, размерами и SHA-256. При повторном запуске уже
загруженные страницы пропускаются. OPS ограничивает один поисковый запрос первыми
2 000 результатами, поэтому скрипт выводит предупреждение для дат с большей выдачей.

## HTTP API

### `GET /healthz`

Быстрая liveness-проверка самого процесса приложения. Endpoint не обращается к базе
данных, поэтому не находится под версионируемым префиксом `/api/v1`.

```bash
curl http://localhost:8000/healthz
```

```json
{
  "status": "ok"
}
```

### `GET /api/v1/version`

Возвращает версию приложения и SHA коммита, из которого собран контейнер:

```bash
curl http://localhost:8000/api/v1/version
```

```json
{
  "version": "0.1.0",
  "commit_sha": "local"
}
```

При сборке в CI/CD вместо `local` передаётся настоящий `${{ github.sha }}`.

### `GET /api/v1/health`

Выполняет end-to-end проверку PostgreSQL и возвращает его версию и время ответа:

```bash
curl http://localhost:8000/api/v1/health
```

Пример успешного ответа:

```json
{
  "status": "ok",
  "dependencies": {
    "postgres": {
      "status": "ok",
      "response_time_ms": 4.2,
      "version": "16.4",
      "error": null
    }
  }
}
```

Если PostgreSQL недоступен, endpoint возвращает HTTP `503` и статус `degraded`.

Все HTTP-ответы содержат заголовок `X-Request-ID`, соответствующий идентификатору
запроса в логах.

## Тесты и покрытие

Запустить тесты:

```bash
uv run pytest
```

Параметры coverage заданы в `pyproject.toml`. Команда выводит непокрытые строки, создаёт
`coverage.xml` и завершается ошибкой, если общее покрытие ниже 85%.

Тестами покрыты:

- liveness endpoint;
- endpoint версии;
- успешная проверка PostgreSQL;
- degraded-сценарий недоступной БД;
- добавление `X-Request-ID`.

Интеграционный тест выполняет полный путь `HTTP → Litestar DI → asyncpg → PostgreSQL`.
Testcontainers автоматически запускает временный PostgreSQL и удаляет контейнер после
теста, поэтому вручную настраивать тестовую БД не нужно. Требуется только запущенный Docker:

```bash
uv run pytest -m integration
```

В GitHub Actions Testcontainers использует Docker runner и выполняет интеграционный тест
автоматически на каждом push.

## Линтер и форматирование

Проверить код:

```bash
uv run ruff check .
uv run ruff format --check .
```

Применить автоматические исправления и форматирование:

```bash
uv run ruff check . --fix
uv run ruff format .
```

Конфигурация Ruff включает pycodestyle, Pyflakes, isort, pyupgrade, проверки именования,
аннотаций типов и дополнительные правила Ruff.

## Pre-commit

Установить Git hook после клонирования репозитория:

```bash
uv run pre-commit install
```

Запустить все hooks вручную:

```bash
uv run pre-commit run --all-files
```

Перед коммитом выполняются Ruff, форматирование, проверки YAML/TOML/JSON, trailing
whitespace, конца файла, размера файлов, merge-конфликтов и поиск секретов через
Gitleaks.

## Docker-образ

Собрать образ локально с метаданными версии:

```bash
docker build \
  --build-arg APP_VERSION=0.1.0 \
  --build-arg APP_COMMIT_SHA=local \
  -t ai-patent-radar:local \
  .
```

Запустить его:

```bash
docker run --rm -p 8000:8000 \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:5432/ai_patent_search \
  ai-patent-radar:local
```

Production-образ устанавливает только runtime-зависимости и запускает приложение от
непривилегированного пользователя `appuser`.

## CI/CD

Workflow находится в `.github/workflows/cicd.yml`.

При любом push выполняется job `quality`:

1. установка зависимостей через `uv sync --frozen`;
2. линтинг;
3. проверка форматирования;
4. тесты с контролем покрытия;
5. проверка Docker Compose.

Только после успешного push в `main` запускается job `publish`, которая собирает образ и
отправляет его в GitHub Container Registry:

```text
ghcr.io/bobrnebobr/ai-patents-search-system
```

Один собранный образ публикуется с двумя тегами:

- `edge` — последняя успешная сборка ветки `main`;
- `sha-<commit>` — неизменяемая сборка конкретного коммита.

SHA также записывается внутрь образа и возвращается endpoint `/api/v1/version`.
Тег `sha-*` позволяет однозначно связать образ с исходным кодом и выполнить откат, а
`edge` предоставляет короткое имя последней успешной сборки.

Скачать опубликованный образ:

```bash
docker pull ghcr.io/bobrnebobr/ai-patents-search-system:edge
```

Workflow публикует образ в registry, но не разворачивает его на отдельном сервере.

## Логирование

Приложение пишет логи в стандартный вывод, что позволяет Docker собирать и ротировать
их. Access-log Uvicorn отключён, чтобы не дублировать запись из middleware. Для каждого
HTTP-запроса регистрируются:

- request ID;
- HTTP-метод и путь;
- статус ответа;
- длительность обработки;
- уровень и источник сообщения.

Пример:

```text
2025-09-09T21:33:01.123 | INFO | a1b2c3d4 | src.app | GET /healthz -> 200 (1.2 ms)
```

## Проверка перед отправкой изменений

```bash
uv run pre-commit run --all-files
uv run pytest
docker compose config -q
```

После успешного commit и push GitHub Actions выполняет CI-проверки. Push в `main`
дополнительно собирает и публикует новую версию контейнерного образа в GHCR.


## Конвейер разметки патентов

В проект добавлен ограниченный конвейер `HTTP/JSONL source → RabbitMQ → FastStream
worker → PostgreSQL + RustFS`. Endpoint задания — `POST /process` (пакет патентов в теле).

```text
POST /process ──publisher confirm──> patent.tasks (max 100 ready)
                                           │ prefetch=2
                                           ▼
                                    FastStream worker
                                    модели загружаются один раз
                                           │
                         ┌─────────────────┴─────────────────┐
                         ▼                                   ▼
                  pipeline_tasks                     RustFS labels/<task>.json
                         │
             3 неуспешные доставки
                         ▼
                  patent.tasks.dlq
```

### Почему это противодавление

`patent.tasks` — durable quorum queue с `x-max-length=QUEUE_MAX_LENGTH` и
`x-overflow=reject-publish`. Publisher confirms включены по умолчанию в FastStream. Когда
очередь заполнена, RabbitMQ отвечает издателю `basic.nack`, а не удаляет старую задачу.

Пакетный источник [scripts/publish_patents.py](scripts/publish_patents.py) читает JSONL
построчно. При NACK он удерживает только текущую задачу, ждёт `Retry-After` и повторяет её.
Поэтому память источника ограничена размером одной записи, а установившаяся скорость
публикации автоматически становится равна скорости освобождения очереди воркерами.

Для HTTP-клиента ожидание недопустимо: `/process` удаляет созданную запись `PENDING` и
немедленно возвращает `503 Service Unavailable` с `Retry-After`. Это **load shedding**:
задача не принимается внутрь системы и ответственность остаётся у клиента. В отличие от
этого JSONL-источник находится внутри управляемого контура и действительно замедляется —
это backpressure.

`WORKER_CONCURRENCY=2`, поэтому `prefetch_count=2`: RabbitMQ одновременно отдаёт одному
процессу не более двух неподтверждённых задач. Это ровно фактическая конкурентность
RabbitMQ subscriber в FastStream. Синхронные inference и S3 `put_object` выполняются
через `asyncio.to_thread`, поэтому event loop не блокируется. Второй процесс worker
получает задачи из той же очереди и удваивает совокупную конкурентность без изменения кода.

### Надёжность

- `AckPolicy.NACK_ON_ERROR`: ACK отправляется только после сохранения JSON в RustFS и
  фиксации URI в PostgreSQL. Ошибка приводит к повторной доставке.
- `x-delivery-limit=3` ограничивает число доставок quorum queue; затем RabbitMQ направляет
  сообщение через DLX в `patent.tasks.dlq`.
- `task_id` — primary key в PostgreSQL, а RustFS key всегда
  `labels/<task_id>.json`. Перед inference воркер проверяет `DONE`, поэтому повторная
  доставка не создаёт второй результат.
- FastStream настроен с `graceful_timeout=60`: при SIGTERM прекращается получение новых
  сообщений, а уже запущенные handlers ожидаются до завершения.

Есть небольшой неизбежный at-least-once интервал между записью объекта в RustFS и UPDATE
PostgreSQL. Повтор в этом интервале безопасен: объект записывается по тому же ключу.

### Формат API

```bash
curl -i http://localhost:8000/process \
  -H 'content-type: application/json' \
  -d '[{"patent_id":"EP-1","title":"Neural search","abstract":"Vector retrieval"}]'
```

Успешный ответ — `202`:

```json
{"task_id":"7d298729-c21c-4a56-8833-b178f3fb46df","status":"PENDING"}
```

При заполненной/недоступной очереди — `503` и `Retry-After: 2`; запись с таким `task_id`
не остаётся в `pipeline_tasks`.

### Запуск

По умолчанию используется локальный backend:

- encoder: `models/bge-m3` (2.1 ГБ, уже находится в репозитории);
- classifier head: `scripts/work/head.pt` и `head_meta.json` (67 МБ).

Скопировать `.env.example` в `.env` и заполнить только `RUSTFS_*`. Секреты в git не
сохраняются. Для проверки MLflow alias вместо локальных файлов установить
`MODEL_BACKEND=mlflow` и заполнить `MLFLOW_*`.

Самый быстрый локальный запуск, без сборки большого Docker image:

```bash
cp .env.example .env
docker compose up -d rabbitmq postgres

# terminal 1
set -a; source .env; set +a
export PIPELINE_ENABLED=true
uv run uvicorn src.app:app --host 0.0.0.0 --port 8000 --no-access-log

# terminal 2
set -a; source .env; set +a
uv run faststream run src.worker:app
```

RabbitMQ Management доступен на <http://localhost:15672> (`patent` / `patent`).
Полностью контейнерный запуск — `docker compose up --build`. Второй worker: `docker compose up -d --scale worker=2 worker`.

### Эксперимент

Сначала создать воспроизводимую сбалансированную выборку из `test` части parquet. Готовая
выборка из 300 записей уже лежит в `data/experiment/patents.jsonl`:

```bash
uv run python scripts/make_experiment_sample.py --size 300 --seed 42
```

Скрипт нагрузки каждую секунду пишет CSV: глубину ready/unacked, принятые задачи/с,
число 503, p95 API, RSS источника и worker, число завершённых задач и среднее полное время
задачи. Перед каждым прогоном очистить таблицу и использовать новое имя очереди либо удалить
старую очередь через RabbitMQ Management.

Один worker, bounded queue:

```bash
docker compose exec -T postgres psql -U postgres -d ai_patent_search \
  -c 'TRUNCATE pipeline_tasks'
uv run python scripts/run_backpressure_experiment.py \
  --duration 120 --queue patent.tasks \
  --output experiments/bounded-1-worker.csv
```

Два worker:

```bash
docker compose up -d --scale worker=2 worker
uv run python scripts/run_backpressure_experiment.py \
  --duration 120 --queue patent.tasks \
  --output experiments/bounded-2-workers.csv
```

Контроль без ограничения запускается на **другом имени очереди**, потому что RabbitMQ не
позволяет переобъявить существующую очередь с другими arguments:

```bash
export BACKPRESSURE_ENABLED=false
export TASK_QUEUE=patent.tasks.unbounded
export DLQ_QUEUE=patent.tasks.unbounded.dlq
# перезапустить app и worker с этими переменными, затем:
uv run python scripts/run_backpressure_experiment.py \
  --duration 120 --queue patent.tasks.unbounded \
  --output experiments/unbounded-1-worker.csv
```

Построить итоговые графики и напечатать сводные числа для переноса в README:

```bash
uv run python scripts/plot_backpressure_results.py \
  experiments/unbounded-1-worker.csv \
  experiments/bounded-1-worker.csv \
  experiments/bounded-2-workers.csv \
  --output experiments/comparison.png
```

Ожидаемые и проверяемые инварианты:

| Режим | Глубина очереди | RSS источника | Скорость при 1/2 worker | Перегрузка API |
|---|---:|---:|---:|---|
| без ограничений | растёт примерно линейно | зависит от реализации источника | источник быстрее worker | задачи принимаются до исчерпания ресурсов |
| bounded, 1 worker | `≤ 100` ready | стабильный | базовая измеренная | немедленный 503 |
| bounded, 2 workers | `≤ 100` ready | стабильный | выше базовой | 503 становится реже |

С локальной настоящей моделью не следует ожидать ровно 2/4 задачи в секунду: скорость
зависит от CPU. Проверяется рост установившейся скорости после добавления второго worker;
`INFERENCE_THREADS=1` не даёт одному inference занять все CPU-ядра. Отдельная smoke-проверка локальных весов дала загрузку 1.39 с и
inference одной пары 7.53 с на текущей машине; это не нагрузочный результат и в итоговую
таблицу эксперимента не подставляется.
