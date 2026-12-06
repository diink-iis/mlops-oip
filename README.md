# MLOps: MNIST + Open Inference Protocol

Учебный inference-сервис: модель с Hugging Face, HTTP/JSON API по Open
Inference Protocol v2, Docker-образ для `linux/amd64`, GitHub Actions → GHCR,
проверки контракта, fuzzing и нагрузочное тестирование.

## Модель и зависимости

Используется [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12):
CNN для распознавания цифр 0–9, файл весов **26 143 байта**. Ревизия и SHA256
зафиксированы в [model.lock.json](model.lock.json). Скачивание происходит
при сборке образа; при запуске контейнера сеть и HF-токен не нужны.

Инференс выполняет [onnx.reference.ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html).
Это простой CPU evaluator из пакета `onnx`; для учебной небольшой модели
он позволяет обойтись без дополнительного ML-runtime. Для промышленной
производительности обычно выбирают специализированный runtime и отдельно
согласуют его с условиями задания.

Верхнеуровневые runtime-зависимости: **fastapi, uvicorn, onnx**. Их штатные
транзитивные зависимости, включая NumPy, protobuf, Pydantic и Starlette,
также присутствуют и открыто перечислены в [requirements.txt](requirements.txt)
и SBOM. Интерпретация allowlist в этом решении — разрешены перечисленные
библиотеки **вместе с их зависимостями**. Если проверяющий разрешает буквально
только пять имён, этот момент нужно согласовать: сам FastAPI требует пакетов,
которых нет в кратком списке задания. `torch`, `transformers`, `onnxruntime`,
`scikit-learn`, Pillow, HF SDK и тестовые библиотеки в образ не устанавливаются.
`pip`, `setuptools`, `wheel` удалены из runtime после установки пакетов.

## Быстрый запуск

```bash
docker build --platform linux/amd64 -t mlops-oip:local .
docker run --rm --cpus=4 --memory=2g -p 8000:8000 mlops-oip:local
```

Образ слушает `0.0.0.0:8000`, запускает четыре процесса Uvicorn, работает от
UID/GID `10001:10001`. Каждый worker загружает модель один раз. Веса, Python
base image, версии Python-пакетов и хеши дистрибутивов зафиксированы. Для
BLAS/OpenMP установлен один поток на worker.

```bash
curl -f http://localhost:8000/v2/health/ready
curl -f http://localhost:8000/v2/models/mnist
python3 scripts/example_client.py
```

`example_client.py` строит запрос по metadata, включая реальные имена и
размеры тензоров. В примере передаётся пустая картинка; её предсказание не
является проверкой качества классификации цифр.

Для разработки без Docker нужен Python 3.11:

```bash
make setup
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Контракт сервиса

Реализован базовый HTTP/JSON-контракт [Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md).
gRPC и дополнительные расширения не заявлены: `/v2` возвращает `extensions: []`.

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2` | Название, версия сервера и расширения |
| GET | `/v2/health/live` | Liveness |
| GET | `/v2/health/ready` | Readiness после загрузки и прогрева модели |
| GET | `/v2/models/mnist` | Сигнатура модели |
| GET | `/v2/models/mnist/ready` | Готовность модели |
| POST | `/v2/models/mnist/infer` | Предсказание |

Все три model-эндпоинта также доступны с `/versions/1`: например,
`/v2/models/mnist/versions/1/infer`. Неизвестные модель и версия возвращают
HTTP 404. Ошибки имеют вид `{"error": "описание"}`. Health возвращает HTTP
200 при успехе; недоступная модель — 503. В теле server readiness используется
`{"live": true}`, как в текущем upstream REST markdown; model readiness —
`{"name": "mnist", "ready": true}`.

`GET /v2/models/mnist` возвращает:

```json
{
  "name": "mnist",
  "versions": ["1"],
  "platform": "onnx_onnxv1",
  "inputs": [{"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}],
  "outputs": [{"name": "Plus214_Output_0", "datatype": "FP32", "shape": [1, 10]}]
}
```

Метаданные тензоров читаются из фактически загруженной ONNX-модели. Клиенту
достаточно знать имя модели `mnist`; сигнатуру запроса он получает из API.

Вход — одна grayscale-картинка 28×28, NCHW, FP32. Для осмысленного
распознавания цифра должна быть светлой на чёрном фоне, значения пикселей —
в диапазоне `[0, 1]`. Сервер принимает **любые конечные представимые FP32
числа** и перед инференсом ограничивает их диапазоном `[0, 1]`. Таким образом,
генератор по одной лишь сигнатуре не должен знать дополнительное ограничение
на значения. NaN, Infinity, строки, bool и числа вне диапазона FP32 дают 400.

`data` принимает плоский массив из 784 чисел или естественную вложенную
форму `[1][1][28][28]`, в row-major порядке. Размеры должны точно совпадать;
batch size равен 1. Ответ содержит десять **logits до softmax**; индекс
максимального значения — предсказанная цифра.

Поддерживаются необязательные `id`, выбор `outputs` и scalar `parameters`.
`id` возвращается без изменения. Отсутствие `outputs` означает все выходы,
`outputs: []` — пустой список выходов. Пользовательские scalar-параметры
принимаются, но не меняют вычисление: расширения параметров не реализованы.
Ограничение тела запроса — 128 КиБ, в том числе при chunked encoding; превышение
даёт 413. Число ожидающих inference-запросов ограничено 32 на worker, при
перегрузке возвращается 503. Health-запросы не занимают очередь инференса.

## Проверки и SBOM

```bash
make test
# Или те же black-box тесты уже запущенного контейнера:
OIP_BASE_URL=http://localhost:8000 python3 -m unittest discover -s tests -v
python3 scripts/audit_image.py mlops-oip:local
docker scout sbom --format spdx --output reports/sbom.spdx.json local://mlops-oip:local
python3 scripts/check_sbom.py reports/sbom.spdx.json
```

Проверяются metadata, обе формы URL, readiness, реальные предсказания,
плоские/вложенные данные, выбранные outputs, request ID, ошибки и лимит
тела. Детерминированный fuzzing строит 76 корректных запросов из metadata,
включая крайние FP32, и проверяет конечность и форму выходов. Некорректные
запросы проверяются отдельно. Это проверка API и устойчивости; она не
измеряет accuracy модели на тестовой выборке MNIST.

`audit_image.py` проверяет фактический размер локального образа `< 1 000 000 000`
байт, non-root UID и версии установленных пакетов. `check_sbom.py` отдельно
сверяет **все Python-пакеты из SBOM** с lock-файлом, включая пакеты вне venv.
OS-пакеты базового Debian остаются в SBOM. В CI SBOM создаётся Syft; локально
можно использовать Docker Scout.

## CI/CD и публикация

Workflow: [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml).

1. На pull request, push в `main` или ручном запуске собирается `linux/amd64`.
2. Проверяются размер, зависимости и offline-загрузка модели.
3. Контейнер запускается с лимитами 4 CPU / 2 ГиБ; выполняются black-box
   тесты, fuzzing и нагрузочные прогоны.
4. Создаётся SPDX SBOM и проверяется allowlist Python-пакетов.
5. Только для `main` образ публикуется в GHCR с тегами `latest` и
   `sha-<полный commit SHA>`, с SBOM и provenance attestations.
6. Проверяются анонимное чтение registry, сжатый размер и `docker pull` без
   credentials. Отчёты и логи сохраняются как artifacts GitHub Actions.

Для публикации подготовленного локального Git-репозитория создайте пустой
репозиторий `mlops-oip` на GitHub и замените `OWNER` своим логином.

```bash
git remote add origin https://github.com/OWNER/mlops-oip.git
git push -u origin main
```

Workflow использует встроенный `GITHUB_TOKEN` с `packages: write`;
отдельный PAT в исходниках или secrets не нужен. При ограничениях организации
администратор должен разрешить публикацию GitHub Packages.

**После первой публикации откройте GitHub → Packages → mlops-oip → Package
settings → Change visibility → Public.** Публичность GitHub-репозитория сама
по себе не гарантирует публичность нового пакета GHCR. До этого последняя
проверка workflow может завершаться ошибкой. Затем перезапустите workflow.
Это соответствует [правилам доступа GHCR](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).

```bash
python3 scripts/verify_public.py ghcr.io/OWNER/mlops-oip:latest
docker pull ghcr.io/OWNER/mlops-oip:latest
docker run --rm --cpus=4 --memory=2g -p 8000:8000 ghcr.io/OWNER/mlops-oip:latest
```

Пока реальный push и анонимный pull не выполнены, пункт «образ доступен в
публичном registry» нельзя считать закрытым. Для сдачи лучше использовать
неизменяемый digest `ghcr.io/OWNER/mlops-oip@sha256:...` из результата workflow.

## Нагрузочное тестирование

```bash
python3 scripts/load_test.py --concurrency 1 --duration 30 --output reports/load-c1.json
python3 scripts/load_test.py --concurrency 4 --duration 30 --output reports/load-c4.json
python3 scripts/load_test.py --concurrency 16 --duration 30 --output reports/load-c16.json
```

Генератор использует только стандартную библиотеку Python, читает metadata,
прогревает сервис, переиспользует HTTP-соединения и проверяет содержимое
каждого ответа. В JSON записываются throughput, p50/p95/p99, HTTP-статусы и
ошибки. Прогоны выполняются последовательно. Методика — closed-loop;
результат не моделирует независимый поток запросов с фиксированным RPS.

Фактические результаты и ограничения стенда — в [reports/load-test.md](reports/load-test.md).

## Что передать проверяющему

- Ссылку на исходники и успешный запуск GitHub Actions.
- Публичный OCI reference, предпочтительно digest.
- Порт `8000`, имя модели `mnist`, версия `1`.
- Команду запуска контейнера и URL `/v2/models/mnist`.
- SBOM и отчёт о нагрузочном тестировании.

Происхождение модели и сведения о лицензировании: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
