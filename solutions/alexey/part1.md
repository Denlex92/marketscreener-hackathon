# MarketScreener · направление рынка на минутных данных

Часть 1 студенческого кейса. По 64 закрытым свечам одного инструмента сервис определяет SELL_HOLD (−1), NEUTRAL (0) или BUY_HOLD (+1). Модель обучена на суточной выгрузке за октябрь 2026 года. На отложенных 1 308 962 окнах Macro-F1 составил **0,5482**. Правило получило 0,3232, постоянный NEUTRAL — 0,2881. [Оценка и ошибки](reports/evaluation.md) объясняют, почему accuracy постоянного класса выше.

## 1. Установка в PowerShell

Проверенная среда — Windows x64, CPython 3.11.9, CPU. Для полного прогона рекомендуем 8 ГиБ доступной памяти и 5 ГиБ свободного места сверх исходных CSV. Это ориентир, минимальная конфигурация не измерялась. Для демонстрации переобучение не требуется. Распакуйте архив и откройте PowerShell в папке MarketScreener рядом с requirements.txt.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m pytest -q tests/test_dataset.py tests/test_metrics.py tests/test_service.py
& $py -m src.demo
& $py -m deployment.smoke
```

Команды запускайте по очереди. В новом окне PowerShell снова задайте $py. Для части 1 предусмотрен 51 тест. Для отдельного прогона добавьте к pytest аргументы tests/test_dataset.py tests/test_metrics.py tests/test_service.py. Демонстрация использует отдельную временную SQLite и часы фикстуры. Первый ответ содержит NEUTRAL и confidence около 0,958086. При повторе после перезапуска получите DUPLICATE. Другие сценарии дают WARMUP, STALE и GAP_OR_DUPLICATE. Команда deployment.smoke проверяет HTTP через 127.0.0.1 на свободном порту и сама останавливает сервер.

При работе с исходным кодом из Git положите полученный отдельно доверенный direction-1m-v1.joblib в artifacts/ либо задайте MS_ARTIFACTS для сервиса. Для оценки с нуля сначала выполните пункты подготовки и обучения ниже. Сохраняйте исходные окончания строк, они входят в SHA-256. Зависимости и их транзитивные версии указаны в requirements.txt. requirements.in перечисляет прямые пакеты.

## 2. Сервис и запрос

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "1"
$env:MS_DB = "data/shadow.sqlite"
$env:MS_FRESH_MS = "90000"
& $py -m uvicorn src.service.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Можно также использовать deployment/run.ps1 для запуска объединённого сервиса. Параметры из .env.example задаются в окружении процесса, автоматической загрузки файла нет. Во втором окне из того же каталога выполните команды ниже.

```powershell
$py = ".\.venv\Scripts\python.exe"
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
$body = & $py -m src.demo --fresh
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

Первый свежий пакет с новым ключом вернёт OK, повтор в пределах срока свежести — SKIPPED с причиной DUPLICATE. Остановите сервер сочетанием Ctrl+C. Для одиночной проверки файла без отдельного процесса используйте следующий пример.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
& $py -m src.demo --fresh | Set-Content -Encoding ascii data/request.json
& $py -m src.infer data/request.json
```

[Пример запроса](fixtures/ready.json) содержит настоящую форму массива и синтетические значения. [Пример ответа](fixtures/result.json) получен при фиксированном времени. Старый файл на обычных часах должен дать STALE. Контракт, контроль времени, восстановление и отказы описаны в [интеграции](reports/integration.md).

## 3. Повтор расчёта от исходных CSV

Работайте в отдельной копии комплекта, поскольку команды пересоздают производные файлы, манифесты и артефакт в этой копии. Источник доступен только на чтение со стороны кода. Указывайте путь к корню согласованной поставки с README.md, raw/marketscreener и manifests. Автоматического скачивания и обращения к внешнему API нет.

```powershell
$py = ".\.venv\Scripts\python.exe"
$ds = "$env:USERPROFILE\Downloads\Хаккатон\marketscreener-2026-10-v1"
& $py -m src.data.audit "$ds"
& $py -m src.data.prepare train validation
& $py -m src.train
& $py -m pytest -q tests/test_dataset.py tests/test_metrics.py tests/test_service.py
& $py -m src.evaluate --freeze
& $py -m src.verify
& $py -m src.evaluate
& $py -m src.charts
& $py -m src.demo
```

Останавливайтесь при ошибке команды. Аудит проверяет состав и SHA-256 каждого файла. Подготовка создаёт разметку и признаки по границам [конфигурации](configs/config.json). Обучение использует 6 потоков OpenMP и не более двух для BLAS. Затем фиксируются хеши модели, протокола и исходников. src.verify сверяет одиночный и пакетный расчёт на валидации. Только src.evaluate без флага формирует тестовые окна и оценивает зафиксированный вариант. Новый подбор по опубликованному test сделает его непригодным для независимой оценки.

Автоматически пересоздаются JSON, CSV и PNG. Пояснения в Markdown и текст сдачи относятся к конкретному выпуску v1. При изменении данных, границ или алгоритма пересмотрите их отдельно. Для текущей поставки полный повтор на той же машине дал побайтово одинаковую модель и отчёт validation. Числа могут не совпасть побайтово на другом процессоре или в иной среде.

## 4. Устройство проекта

| Этап | Реализация и результат |
|---|---|
| Аудит и массивы по symbol | src/data/audit.py → data/processed, manifests/dataset-manifest.json |
| Окна и классы | src/data/prepare.py, src/labels/direction.py → отдельные X, y, timestamp, symbol в data/features по выборкам |
| Признаки | src/features/builder.py → единый расчёт для пакетного и одиночного входа |
| Выбор и обучение | src/train.py и src/models/core.py → artifacts, manifests/model-manifest.json, reports/validation.json |
| Независимая оценка | src/evaluate.py → reports/test.json, разрезы CSV, отдельные data/predictions |
| Сервис | src/service/app.py → src/infer.py → src/transport/mock.py → локальная SQLite |
| Проверки | tests, src/verify.py, src/demo.py, deployment/smoke.py |

[Аудит и разметка](reports/data-audit.md) · [Протокол](configs/protocol.md) · [Карточка модели](reports/model-card.md) · [Проверки выпуска](reports/reproduction.md)

## 5. Обновление и откат

1. Соберите новую версию в отдельной папке и укажите новый version в конфигурации до обучения. Сохраняйте согласованный набор исходников, схем, манифестов, окружения и модели. Прогоните тесты и сравните SHA-256 с доверенным манифестом.
2. Запустите второй локальный экземпляр на другом порту и с тестовой базой. Проверьте /ready, демонстрацию и повтор. После проверки остановите прежний экземпляр и запустите весь новый выпуск с тем же постоянным путём MS_DB. Для переноса между каталогами задайте абсолютный путь к базе.
3. Для отката остановите текущий экземпляр, вернитесь к предыдущей папке и её окружению, сохраните путь к прежней базе. Перезапустите, проверьте версию и дедупликацию. Не подменяйте один joblib при несовпадающей схеме.

## 6. Ограничения

Результат основан на одном месяце, 41,31% направленных серий пропущено. Срок свежести и интерпретация timestamp как начала минуты приняты для локальной демонстрации. Требуются сверка RD, договорённость об обязательных полях и проверка на реальном тестовом API. Части 2–5 описаны в [расширенной оценке](reports/extended.md). Получатель локальный, отправки торговых заявок нет.
