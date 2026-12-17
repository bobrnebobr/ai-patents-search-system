# Наблюдаемость патентного конвейера

Стенд показывает путь задачи `CLASSIFY_PATENTS`: HTTP `POST /api/v1/tasks` или пакетный
JSONL-источник → RabbitMQ → FastStream worker → inference → результат в PostgreSQL и S3.
В штатном воркере классификатор и энкодер загружаются по alias из MLflow.

## Запуск

Обычный `docker compose up -d` запускает приложение и его зависимости. JSON-логи идут
в stdout, SDK отключён по умолчанию. Для проверок используйте отдельный проект Compose
с собственной базой и брокером. Перед запуском проверьте свободные порты.

```bash
export OTEL_SDK_DISABLED=false
export QUEUE_MAX_LENGTH=12 RETRY_AFTER_SECONDS=1
export WORKER_CONCURRENCY=1 TASK_SLO_SECONDS=10
export APP_PORT=18000 POSTGRES_PORT=15432 RABBITMQ_PORT=15682
export RABBITMQ_MANAGEMENT_PORT=15683 GRAFANA_PORT=13000
```

Сигналы можно запускать по одному. SDK экспортирует трейсы и метрики по OTLP/HTTP.
При запуске только одного сигнала задайте `none` для второго экспортера.

| Профиль | Компоненты | Настройка SDK |
|---|---|---|
| `logs` | Alloy и Loki | `OTEL_SDK_DISABLED=true` |
| `traces` | Collector и Tempo | `OTEL_SDK_DISABLED=false OTEL_METRICS_EXPORTER=none` |
| `metrics` | Collector и Prometheus | `OTEL_SDK_DISABLED=false OTEL_TRACES_EXPORTER=none` |
| `observability` | Все компоненты и Grafana | `OTEL_SDK_DISABLED=false`, оба экспортера `otlp` |

Параметры SDK и пароля Grafana описаны в `.env.example`. `OTEL_SERVICE_NAME` задаётся
для каждого сервиса в Compose. `service.instance.id` берётся из hostname контейнера,
поэтому две реплики различимы. Остальные resource-атрибуты можно задать в
`OTEL_RESOURCE_ATTRIBUTES`. Для стенда выбран `parentbased_always_on`. На большом потоке
стартовый вариант — `parentbased_traceidratio`, например с долей `0.05`. Если необходимо
сохранять все ошибки, собирать спаны до решения и применять tail sampling с ограничением
памяти и окном, достаточным для ожидания в очереди и повторных доставок.

### Проверка модели из MLflow

Подготовьте веса для `worker` через `make search-models` и настройте `MLFLOW_*`, `S3_*`.
Для записи результата используйте выделенный тестовый бакет. Настройки модели
`ENCODER_MODEL_URI` и `CLASSIFIER_MODEL_URI` должны указывать на доступные alias.

```bash
docker compose -p patent-observability --profile observability up -d --build
uv run python -m scripts.exercise_patent_pipeline --base-url http://127.0.0.1:18000 smoke --require-mlflow
```

Успешный прогон возвращает `task_id` и точные версии моделей. Найдите этот ID в Loki, затем откройте
трейс и разберите спаны `publish`, `process`, `inference` и запись результата.

### Управляемая нагрузка и отказы

В нагрузочном режиме тот же FastStream worker и тот же PostgreSQL работают с небольшой
детерминированной моделью и тестовым хранилищем. Режим позволяет сравнить пропускную
способность реплик и воспроизвести ошибку inference. Он измеряет конвейер и не служит
бенчмарком качества или скорости модели MLflow.

```bash
dc() { docker compose -p patent-pipeline-load -f docker-compose.yml -f observability/compose.load-test.yaml --profile observability "$@"; }
dc up -d --build
uv run python -m scripts.exercise_patent_pipeline generate --count 256
dc run --build --no-deps -e SOURCE_RUN_ID=load-test source
```

Генератор пишет в `data/pipeline-input/patents.jsonl`. Для повторного прогона передайте
новое имя через `generate --output data/pipeline-input/<файл>.jsonl` и укажите
`source /input/<файл>.jsonl` в `dc run`. Сохраните завершившийся контейнер источника,
чтобы Alloy успел собрать его логи.

Откройте Grafana по адресу `http://127.0.0.1:13000`, логин `admin`, пароль из
`GRAFANA_ADMIN_PASSWORD`. Дашборд «Конвейер» и алерты появятся автоматически.
В другом терминале после старта источника:

1. Сравните ready с лимитом и отдельно проверьте unacked. RabbitMQ quorum может кратковременно
   превысить порог, пока издатель получает отказ. Чтобы алерт воспроизводимо перешёл в
   Firing, после заполнения выполните `dc stop worker`, оставив источник работающим.
   Дождитесь Firing, затем верните одну реплику командой `dc up -d --scale worker=1 worker`.
2. Запустите `dc up -d --scale worker=2 worker`. На том же графике видно рост общей
   пропускной способности и скорость каждой реплики. Выбирайте одинаковые окна
   устойчивой нагрузки и исключите холодную загрузку и слив очереди.
3. Под нагрузкой выполните `dc stop worker` для демонстрации graceful shutdown,
   либо остановите одну реплику через `docker stop` по её имени. Сопоставьте логи
   `shutdown` и завершение задач, которые реплика уже получила. Затем восстановите worker.
4. Вызовите `uv run python -m scripts.exercise_patent_pipeline --base-url http://127.0.0.1:18000 flood`.
   В ответе будет число `503`. Сопоставьте время с панелью HTTP и откройте трейс отказа.
5. После освобождения места вызовите
   `uv run python -m scripts.exercise_patent_pipeline --base-url http://127.0.0.1:18000 poison`.
   Задача валидна, но модель управляемо падает. По её ID найдите попытки и reject,
   в Grafana покажите наличие сообщения в DLQ и дождитесь Firing.
6. Выполните `dc stop otel-collector` и повторите `smoke` после освобождения очереди. Задача должна завершиться.
   Экспортеры работают с ограниченным временем и очередью. При длительном простое
   часть телеметрии теряется. Запустите Collector снова через `dc start otel-collector`.

## Как смотреть сигналы

Проверка provisioning, скрейпа RabbitMQ и дерева спанов по конкретной задаче:

```bash
uv run python -m scripts.check_pipeline_telemetry --grafana-url http://127.0.0.1:13000 --task-id YOUR_TASK_ID
```

Если пароль Grafana задан в `.env`, перед проверкой передайте его через переменную
`GRAFANA_ADMIN_PASSWORD` в окружении команды. Скрипт использует `admin` по умолчанию.

- История задачи в Loki: `{service=~".+"} | json | task_id="<uuid>"`.
- История пакетного прогона: `{service=~".+"} | json | run_id="load-test"`.
- Ошибки за 15 минут: `{level=~"ERROR|CRITICAL"}` с окном `Last 15 minutes`.
- Из лога откройте ссылку Trace. В Tempo откройте Logs for this span, чтобы вернуться
  к логам с тем же `trace_id`. Поля `task_id`, `trace_id`, `span_id` и `run_id`
  остаются в JSON. В Loki индексируются только `service`, `level`, `env`.
- Различайте ожидание источника после NACK, ожидание delivery от момента publish
  и inference. Для повторной доставки номер попытки и `redelivered` показаны отдельно.
  Полное время задачи считается от создания до терминального состояния.
- При падении БД до регистрации попытки RabbitMQ может сам перенести сообщение в DLQ
  по лимиту доставок. Это видно по глубине и алерту DLQ. Событие приложения
  `worker.task.dlq` относится к явному отклонению сообщения без повторной доставки.

## Почему этот стек

- **Alloy и Loki.** Alloy читает stdout по Docker API и отбирает контейнеры по
  `com.docker.compose.project`. Сокет подключён `:ro`. Loki индексирует ограниченный
  набор меток, а UUID ищутся внутри JSON. Приложение пишет в stdout и не зависит от Loki.
- **OTel Collector и Tempo.** W3C `traceparent` передаётся по RabbitMQ. При восстановлении
  публикации источником контекста служит сохранённый payload, а в executor контекст
  копируется явно. Collector принимает OTLP, применяет `memory_limiter` перед `batch`,
  ограничивает очереди и время повторов. Tempo хранит трейсы 48 часов.
- **Prometheus.** Поток метрик приложения идёт через OTLP в Collector. Короткоживущий
  источник отправляет снимки во время работы и выполняет финальный flush, иначе он может
  завершиться между scrape. Broker доступен постоянно, его очередь и DLQ собираются
  обычным pull на `rabbitmq:15692` через `/metrics/detailed`.
- **Grafana.** Источники данных, дашборд и алерты восстанавливаются из provisioning.
  Порог 90% и выдержка минуты отсекают краткие всплески очереди. Одна задача в DLQ уже
  требует разбора, для этого алерта выдержка 20 секунд.

Пропускную способность сравниваем по `rate` счётчиков, а p95/p99 считаем через
`histogram_quantile` по сумме bucket-рядов, сохраняя `le`. Среднее от перцентилей
реплик не даёт перцентиль всего стенда. Для SLO смотрим долю успешно завершённых задач
в бакете `TASK_SLO_SECONDS` среди всех завершённых. Порог — 99%, бюджет ошибок — 1%.

Оценка кардинальности для одного API и двух воркеров: 11 конечных границ гистограммы
дают 14 рядов на комбинацию (`+Inf`, `_sum`, `_count`). Если наблюдаем 8 шаблонов
маршрутов, 2 метода и 5 кодов, верхняя оценка для HTTP-латентности — `8 × 2 × 5 × 14 = 1120`
рядов. Для inference с 9 границами и двумя экземплярами — `2 × 12 = 24` ряда.
Рядов меньше, если некоторые комбинации фактически не встречаются. Метка `task_id`
на счётчике создаст минимум 6000 дополнительных рядов для 6000 задач. В метрики такие
поля не попадают.

Лимиты наблюдаемости: Alloy 128 МиБ, Loki 256 МиБ, Collector 160 МиБ,
Tempo 320 МиБ, Prometheus 320 МиБ, Grafana 256 МиБ. Суммарно 1440 МиБ.
Один снимок `docker stats` во время контрольного прогона на 256 задачах:

| Alloy | Loki | Collector | Tempo | Prometheus | Grafana | Всего |
|---:|---:|---:|---:|---:|---:|---:|
| 56,14 МиБ | 95,69 МиБ | 38,27 МиБ | 191,90 МиБ | 34,31 МиБ | 124,60 МиБ | 540,91 МиБ |

В 30-секундных окнах до и после масштабирования источник публиковал 0,92 и 1,61 задачи/с,
а воркеры завершали 0,89 и 1,56 задачи/с (примерно 1,75×). Обе реплики видны отдельно.
Источник опубликовал все 256 задач и зафиксировал 322 отказа с повтором в этом прогоне,
включая намеренную остановку воркеров для проверки алерта. Отдельная HTTP-нагрузка дала
130 ответов `503` из 144 запросов. Это результаты контролируемой нагрузки на данном стенде.

Снять новый снимок памяти можно командой:

```bash
docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}' $(dc ps -q alloy loki otel-collector tempo prometheus grafana)
```
