> Исторический документ. Пути запуска и команды относятся к исходному релизу, а не к V10.3. Актуальный запуск: `start_kpx.bat` из корня проекта.

# Переход с v01 на v02

## После завершения FAST v01

1. Дождитесь окончания v01 и сохраните каталог `<ROOT>/campaigns/<FAST_ID>`. Если рядом есть каталог `<ROOT>/references`, сохраните его вместе с `reference_index.json`. Для архивной передачи используйте полный `analysis_for_chat.zip`.
2. Распакуйте v02 в отдельный каталог. Используйте тот же идентификатор кристалла, калибровочные CSV, настройки .env и карту масок. Скопируйте нужные пользовательские значения в файл конфигурации v02. При использовании целого конфигурационного файла v01 новые параметры получают значения v02 по умолчанию.
3. Откройте завершенный результат. `--results-dir` указывает, где появится `reanalysis/<FAST_ID>-<ID>`. Эталоны сначала ищутся рядом с исходной кампанией.

```text
python run_calibration_campaign.py --mode analysis --source "<ROOT>/campaigns/<FAST_ID>" --results-dir "<OUTPUT>"
python run_calibration_campaign.py --mode analysis --source "<ROOT>/campaigns/<FAST_ID>/analysis_for_chat.zip" --results-dir "<OUTPUT>"
```

Команда принимает также `analysis_overview.zip`. Для него сохраняется готовый комплект сводных файлов со статусом `overview_only`. Повторный расчет требует первичной базы из полного архива или каталога кампании. Для независимого пересчета фитированных профилей добавьте `--recompute-profiles`.

## Карты и эталоны

Выберите в `SINGLE_COMPARATOR` нужный компаратор, затем укажите каталог исходного FAST. В качестве источника карт подойдет распакованный полный архив с `metadata/campaign.json` и `raw/campaign.sqlite`. Аппаратные измерения запускайте в свободное время на стенде.

```text
python run_calibration_campaign.py --mode scurves --source "<ROOT>/campaigns/<FAST_ID>" --results-dir "<NEW_ROOT>" --conservative
python run_calibration_campaign.py --mode verification --source "<ROOT>/campaigns/<FAST_ID>" --results-dir "<NEW_ROOT>" --conservative
```

Для использования прежнего реестра задайте `--results-dir "<ROOT>"` и `REFERENCE_POLICY = "reuse"` либо `"require"` в конфигурации. `reuse` создает недостающий эталон, `require` требует готовый совместимый эталон. В чистых режимах `full_single` и `full_all` при наличии всего комплекта УПО не открывается. `refresh` формирует новый вариант с сохранением прежнего файла. Пример чтения готовых эталонов при политике `require`:

```text
python run_calibration_campaign.py --mode full_single --results-dir "<ROOT>" --conservative
```

## Продолжение прерванной v01

Явно укажите существующий каталог `<ROOT>/campaigns/<ID>` после остановки прежнего процесса. Можно работать с копией всего `<ROOT>`, включая незакрытые базы и их WAL. Выберите тот же режим и оставьте прежние параметры съемки, условия повторного использования эталонов, версию калибровочных CSV и идентификатор кристалла.

```text
python run_calibration_campaign.py --mode fast --resume-from "<ROOT>/campaigns/<FAST_ID>" --conservative
```

Перед продолжением v02 сопоставляет сигнатуры. Сохраненная экспозиция определяется ключом `scan, global_code, repeat`. Записи `started` без кадра получают статус `uncertain`. Новая попытка записывается отдельно. Откат возможен путем открытия резервной копии, созданной до перехода. Одна лишь замена программы не восстанавливает состояние каталога на предыдущий момент.

## Новый запуск

Выберите новый корень, если нужен новый набор данных без автоматического выбора незавершенной кампании. Для аппаратных настроек консервативного режима используйте `--conservative`.

```text
python run_calibration_campaign.py --mode fast --results-dir "<NEW_ROOT>" --conservative
python run_calibration_campaign.py --mode profiling --samples 10 --results-dir "<OUTPUT>"
```
