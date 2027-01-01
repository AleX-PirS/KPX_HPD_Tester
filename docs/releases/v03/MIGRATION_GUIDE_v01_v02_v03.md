> Исторический документ. Пути запуска и команды относятся к исходному релизу, а не к V10.3. Актуальный запуск: `start_kpx.bat` из корня проекта.

# Переход на KPX v03

1. Дождитесь окончания активного FAST v01 и сохраните каталог `<ROOT>/campaigns/<FAST_ID>` вместе с относящимися к нему эталонами и реестром.
2. Распакуйте v03 отдельно. Сохраните параметры кристалла, таблицы DAC и маску пикселей. Выпуск собран на конфигурации с `MODE = "fast"` и `CHIP_ID = "NO_SENSOR"`.
3. Повторите анализ в отдельном корне, затем откройте исходную кампанию или продукты анализа по необходимости.

```text
python run_calibration_campaign.py --mode analysis --source "<ROOT>/campaigns/<FAST_ID>" --results-dir "<OUTPUT>"
python run_calibration_campaign.py --mode analysis --source "<ROOT>/campaigns/<FAST_ID>/analysis_for_chat.zip" --results-dir "<OUTPUT>"
python run_campaign_monitor.py --campaign "<ROOT>/campaigns/<FAST_ID>"
```

В старой SQLite отсутствуют новые счетчики условных повторов. Исходная база читается в прежнем формате. Для запуска S-кривых или независимого контроля по картам выберите компаратор и укажите исходный каталог.

```text
python run_calibration_campaign.py --mode verification --source "<ROOT>/campaigns/<FAST_ID>" --results-dir "<NEW_ROOT>"
python run_calibration_campaign.py --mode scurves --source "<ROOT>/campaigns/<FAST_ID>" --results-dir "<NEW_ROOT>"
```

Флаг `--plan` показывает параметры сокращенного эталона. При необходимости полного протокола добавьте `--strict-reference` либо установите глобальный диапазон 0-1023 и `REFERENCE_REPEAT_POLICY = "fixed"` с двумя повторами. `REFERENCE_POLICY = "require"` выбирает готовые строго совместимые записи. `reuse` при отсутствии совместимого эталона его измеряет. `refresh` создает новый вариант.

```text
python run_calibration_campaign.py --plan
python run_calibration_campaign.py --plan --strict-reference
python run_calibration_campaign.py --mode full_single --strict-reference --results-dir "<ROOT>"
python run_calibration_campaign.py --mode full_single --resume-from "<ROOT>/campaigns/<ID>" --no-gui
```

Для продолжения укажите остановленную кампанию с первоначальными физическими параметрами, режимом и политикой эталонов. v03 восстанавливает научный протокол из записи кампании, а для v01/v02 выбирает исходную полную сетку с фиксированными повторами. Если прежний процесс мог прервать SQLite между commit, храните относящиеся к той же копии файлы WAL.

Ретроспектива на старом фиксированном эталоне запускается отдельно от измерительной программы.

```text
python -m calibration_campaign.reference_study --reference "<ROOT>/references/<CHIP>/<DB>.sqlite" --campaign "<ROOT>/campaigns/<ID>" --output "<RETROSPECTIVE>"
```
