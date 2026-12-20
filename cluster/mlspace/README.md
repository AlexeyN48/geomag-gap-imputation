# Очередь расчётов бенчмарка

Локальные команды формируют план, исполняют его по зависимостям и проверяют результаты. Для ML Space есть имитатор отправки. Проверка реального контейнера, подключённого хранилища и жизненного цикла задания на платформе остаётся отдельным этапом. [Пример ML Space](https://github.com/mrsndmn/mlspace_jobs_demo)

## Первый запуск в ML Space

Пробное задание проверяет один шаг обучения MOMENT на Wingst для F с сидом 1234 и короткую валидацию за 2023 год. Скрипт ограничивает установку зависимостей и расчёт 30 минутами после старта. Для него нужен один GPU и доступ к PyPI и индексу PyTorch. Запуск сохраняет веса и настройки в `cluster/mlspace/pilot/output/` относительно каталога распакованного архива.

1. Готовый YAML настроен для воркспейса `a023-mts`, региона `SR004`, аллокации `alloc-airi-projects-master-a100-sr004` и очереди `a023`. Проверьте доступный тип экземпляра с одним GPU. В YAML задан `a100.1gpu`. [Выбор аллокации и очереди](https://cloud.ru/docs/aicloud/mlspace/concepts/guides/guides__allocations/guides__allocations-jobs__runtask-queue)
2. Загрузите `report/ijcai/mlspace_pilot/geomag-pilot.tar` и распакуйте его в отдельный записываемый каталог на NFS. В готовом YAML задан `/mnt/shared_ru.ml.SZ-4_000422/geomag-pilot` на `a023-mts-new`. [Подготовка файлов на NFS](https://cloud.ru/docs/aicloud/mlspace/concepts/guides/guides__mt/environments__model-training__training-process)
3. Если аллокация, очередь, путь распаковки или тип экземпляра отличаются, поправьте `job.policy.allocation_name`, `job.policy.queue_name`, `job.script` и `job.resource.instance_type` соответственно.
4. Настройте CLI под нужный воркспейс и регион. Из PowerShell в корне проекта выполните команды ниже, подставив имя профиля. `Pending` означает, что Cloud.ru принял задание и ожидает ресурсы. [Настройка CLI](https://cloud.ru/docs/aicloud/mlspace-cli/topics/quickstart) · [Отправка задания](https://cloud.ru/docs/aicloud/mlspace-cli/topics/references__job-submit)

```powershell
mls job submit --config .\report\ijcai\mlspace_pilot\geomag-pilot.yaml --profile YOUR_PROFILE
mls job status JOB_NAME --profile YOUR_PROFILE
```

Пакет можно пересобрать в новый каталог командой `python -B -X utf8 cluster/mlspace/prepare_pilot.py --out PATH`. Для генерации только YAML используйте `--manifest-only` с аргументами `--remote-root`, `--instance-type`, `--allocation-name` и `--queue-name`.

## Планирование из PowerShell

```powershell
python -B -X utf8 cluster/mlspace/plan.py --stage train --station WNG --input F --seed 1234 --dry-run
python -B -X utf8 cluster/mlspace/plan.py --jsonl validation-plan.jsonl
python -B -X utf8 cluster/mlspace/plan.py --scope csdi --samples 5 --jsonl csdi-plan.jsonl
```

Первый вызов показывает ровно одно задание. Полный план валидации охватывает 50 обучений MOMENT, 350 прогнозов сетей, 12 прогонов PCHIP и seadec, три расчёта интервалов, сводку по сидам и проверку У16–У24 за 2023 год. Экспорт выбранного этапа включает его зависимости. Экспорт CSDI также формирует полный план по 1024 окна на длину.

Проверьте пути к `data/<код>_<год>.npz`, `models/comp/moment_best.json`, файлам в `models/pretrained/MOMENT-1-large/` и полученным парам `.pt` и `.json` в `models/comp/seeds/`. Используйте отдельную рабочую копию с этой структурой и постоянным записываемым хранилищем для новых результатов. В ней должны находиться исходные файлы Python, `PROTOCOL.md`, `requirements.txt` и модули CSDI из `report/ijcai/build` и `analysis/csdi-padding-8h-20261101`. Пути в планах относительные. Сценарий итоговых расчётов запускается с копии, где заранее сохранён тот же проверенный код.

## Локальная очередь

```powershell
python -B -X utf8 cluster/mlspace/run_local.py validation-plan.jsonl
python -B -X utf8 cluster/mlspace/plan.py --stage baseline --station ARS --jsonl arti-baselines.jsonl
python -B -X utf8 cluster/mlspace/run_local.py arti-baselines.jsonl --execute
```

Без `--execute` выводится состояние задач. Последняя команда запускает только PCHIP и seadec за 2023 год. Для исполнения одного задания используйте `worker.py <план> <ID>`. Журнал каждого запуска и состояние сохраняются в `cluster/mlspace/state/`. Исполнитель сверяет хеши входов, кода и готовых результатов. Для PCHIP он воспроизводит исходный план окон. Для остальных методов сверяет с эталоном год, 12 длин, 1024 окна, метки возмущённости, позиции пропусков и наблюдения. Интервалы и сводка проходят проверку полноты. Для прерванного обучения `--retry` использует принадлежащий ему файл `.resume` при совпадении входов и кода. Перед повтором после аварийного завершения убедитесь, что предыдущий процесс остановлен.

Для прогона имитации используйте `simulate_submit.py <план> --state <файл> --gpu-limit 1`. Ключ `--complete <ID>` отмечает завершение симулированного задания, чтобы проверить передачу управления зависимым задачам.

## Границы очереди

Генератор, локальный исполнитель и имитатор работают с валидацией за 2023 год. Планы прежних версий с заданиями за 2021 или 2024 год отклоняются при чтении. Для CSDI с чётным числом прогнозов используется нижний из двух центральных элементов, как в текущей обёртке PyTorch.
