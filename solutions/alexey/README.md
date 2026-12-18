# MarketScreener · комплект для проверки

**Выпуск 1.0 · 18 декабря 2026 года.** Команда МИФИ. По 64 закрытым свечам одного инструмента сервис возвращает два самостоятельных результата на последней минуте. Первый описывает направление, второй оценивает разворот. Оба используют только OHLCV. Поле RD сохранено в контракте для совместимости. Полный эксперимент с RD и итоговым решением поставляется отдельно в этом же комплекте.

## Быстрый старт

[Что проверяли](reports/acceptance.md) · [Карточка моделей](reports/profile.md) · [Сравнение с RD и без него](reports/api_comparison.json) · [Эмуляция торговли](reports/api_replay.json) · [Архив весов](MarketScreener-Models.zip)

Скачайте [ZIP всей ветки с кодом и весами](https://github.com/Denlex92/marketscreener-hackathon/archive/refs/heads/feature/submission-v1.zip). Распакуйте его и откройте PowerShell в папке `solutions/alexey`. Вариант через Git приведён ниже. Если папка уже открыта, переходите сразу к проверке архива.

~~~powershell
git clone --branch feature/submission-v1 --single-branch https://github.com/Denlex92/marketscreener-hackathon.git marketscreener-v1
Set-Location marketscreener-v1/solutions/alexey
~~~

В архиве весов 11 файлов joblib. Загружайте только модели из доверенных источников. Проверка на Windows x64 выполнена с CPython 3.11.9 на CPU. Для демонстрации достаточно синтетических примеров из репозитория. Доступ к данным заказчика и ключи API не требуются.

~~~powershell
$archive = ".\MarketScreener-Models.zip"
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne "1cc032aeba909539d86fca9a08569f7eac9e912707e6d4f2146b94212d4ea16e") {
    throw "Контрольная сумма архива весов не совпала"
}
Expand-Archive -LiteralPath $archive -DestinationPath .
~~~

После распаковки в папке `artifacts` должны лежать 11 моделей. В отдельном комплекте для сдачи в папке `project` они уже распакованы. В обоих случаях дальше выполните команды ниже.

~~~powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MS_REQUIRE_MODELS = "1"
& $py -m pytest -q
& $py -m deployment.check_submission
& $py -m deployment.check_http
~~~

Ожидается 126 успешных тестов. Первая демонстрация запускает два локальных HTTP-сервера на свободных портах. Получатель принимает два разных результата. Повтор после перезапуска, разрыв, WARMUP и устаревшее окно не создают сигналов. Во второй демонстрации передаются 46 сообщений, включая решения BUY, SELL и NO_SIGNAL. Точный результат синтетического теста равен 4 BUY, 3 SELL и 5 NO_SIGNAL. Сессии используют временные базы.

## Основной сервис и живой пример

~~~powershell
& $py -m uvicorn src.service.acceptance:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
~~~

Из второго окна PowerShell в том же каталоге выполните следующие команды.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
Invoke-RestMethod http://127.0.0.1:8000/v1/ready
& $py -m deployment.send_example
Invoke-RestMethod http://127.0.0.1:8000/metrics
~~~

Проверки доступны также по GET /health и /ready. Вход POST /v1/windows. Используется внутренний тестовый получатель SQLite. При повторе той же минуты ожидается DUPLICATE. Статические fixtures/acceptance.json и acceptance-results.json относятся к фиксированному времени теста. Для текущих часов используйте send_example. Конфигурация в .env.example задаётся через окружение. Внешнему получателю и бирже ничего не передаётся.

## Выбор модели и ограничения

| Задача | Период | Macro-F1 | Правило | Частый класс |
|---|---|---:|---:|---:|
| Направление 1m без RD | 24–27 октября | 0,4371 | 0,3232 | 0,2881 |
| Направление 1m с RD, исследование | те же окна | 0,5482 | 0,3232 | 0,2881 |
| Разворот на текущей минуте без RD | 24–27 октября | 0,5886 | 0,5471 | 0,3092 |

В записи API 18 декабря для направления на 934 окнах получены 0,2525 без RD и 0,2531 с RD. Правило дало 0,2813, частый класс 0,2439. Для разворота 1 056 подтверждённых окон дали 0,6149. Условия этих выборок различаются. Результат с RD на исторических данных не доказывает качества в реальном времени. Основной сервис принимает решения независимо от RD.

[Карта приёмки](reports/acceptance.md) · [Аудит](reports/data-audit.md) · [Оценка без RD](reports/extended.json) · [Разворот на последней свече](reports/turn-now.json) · [Сравнение API](reports/api_comparison.json) · [Эмуляция](reports/api_replay.json) · [Схема](manifests/acceptance.json).

## Отдельная проверка API

Для воспроизведения ответов в исходном формате нужны локальные JSON-файлы, названные по времени приёма в миллисекундах Unix. В основной поставке нет исходных данных, паролей и приватных журналов. Первый прогон из сохранённых пакетов и новый поток используют разные каталоги. Передайте путь к локальной записи через MS_PACKETS.

~~~powershell
& $py -m deployment.shadow $env:MS_PACKETS data/replay
& $py -m deployment.evaluate_stream data/replay data/paired.json
~~~

Сводка data/replay/summary.json содержит покрытие, классификацию и виртуальные сделки. Для воспроизведения отчёта от 18 декабря добавьте к первой команде параметр --end-ms 1797620910984 на исходной записи. Папка с результатами привязана к диапазону и режиму запуска. Для другой проверки укажите новый каталог.

Если организатор предоставил доступ, но сборщик ещё не запущен, Windows-сборщик deployment.collect получает только согласованные окна GET /api/ml/ds/feature-windows один раз в минуту. Авторизация через MS_AUTH в окружении процесса. После запуска полученные ответы появляются в data/feed/raw. Не запускайте второй сборщик для уже работающего потока. Остановка через файл data/feed/collect.stop. В отдельном окне запустите наблюдение за новыми пакетами с текущего времени.

~~~powershell
& $py -m deployment.collect data/feed
~~~

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$start = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
& $py -m deployment.shadow data/feed/raw data/forward --watch --start-ms $start
~~~

Для остановки создайте data/forward/stop. Повторный запуск требует убрать файл остановки и сохранить исходное значение start-ms. Результаты нельзя суммировать с восстановленной историей. Комиссии и ограничения описаны в отчёте. Внешний транспорт не настроен.

## Обучение и расширенный режим

Для повтора нужны исходные октябрьские CSV с их контрольными суммами. Выполняйте пересборку в отдельной копии. В каталоге с установленной .venv задайте MS_DATASET с путём к корню marketscreener-2026-10-v1 и запустите команду ниже. Скрипт выполняет аудит, временную разбивку, обучение, оценку, проверку совпадения признаков и тесты. Подробные команды для отдельных этапов приведены в [part1.md](part1.md) и [UNIFIED.md](UNIFIED.md).

~~~powershell
& .\deployment\reproduce.ps1 -Dataset $env:MS_DATASET
~~~

Чтобы проверить старшие интервалы, развороты с задержкой одного бара и итоговое решение, используйте отдельную БД и фабрику исходного эксперимента. Это демонстрация с архивным RD. Результат основной модели разворота t не подставляется в решение, обученное с другой временной привязкой.

~~~powershell
$env:MS_DIRECTION_FEATURE_SET = "all"
$env:MS_DB = "data/extended.sqlite"
& $py -m src.showcase
& $py -m uvicorn src.service.unified:create_app --factory --host 127.0.0.1 --port 8001 --workers 1 --no-access-log
~~~

[Результаты частей 2–5](reports/extended.md) · [Архитектура расширенного сервиса и откат](reports/service-v2.md) · [Методика направления с RD](reports/evaluation.md).

Не заявляем готовность к промышленному запуску. Для 4h и 1D переданы агрегатор и проверка накопления истории. Обученных моделей этих интервалов нет. Рабочий запуск проверен на Windows CPU через Python. Docker относится к расширенному профилю и не входит в подтверждённый запуск.
