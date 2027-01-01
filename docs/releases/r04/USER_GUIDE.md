> Исторический документ. Пути запуска и команды относятся к исходному релизу, а не к V10.3. Актуальный запуск: `start_kpx.bat` из корня проекта.

# Запуск MGPD_DIRECT_r03

Команды выполняются из каталога, содержащего `mgpd_direct`, `tools` и `pyproject.toml`. Для ядра проекта достаточно Python 3.10 или новее. Тесты интеграции используют зависимости исходного v05. Для всех примеров ниже IP стенда не нужен.

## Быстрый запуск на Windows и Linux

```powershell
python -m mgpd_direct
.\run_demo.ps1 --mode DIRECT_FAST --frames 2 --output .\run_fast
python tools/test_offline.py
```

```bash
python3 -m mgpd_direct
./run_demo.sh --mode DIRECT_COMPAT --frames 2 --output ./run_compat
python3 tools/test_offline.py
```

При необходимости установить собственную команду `mgpd-direct` из исходников, используя уже доступный setuptools>=61.

```bash
python -m pip install --no-deps --no-build-isolation .
mgpd-direct inspect-burst --periods 1000
```

Запуск без аргументов выполняет автономный DIRECT_COMPAT. CLI создает новый выходной каталог и сохраняет строки JSON с фазами, а также `.frame` по одному на успешную экспозицию. Для повторного прогона указать другой выходной путь. Описание формата приведено в MATRIX_CODEC_VALIDATION.md. Виртуальное время не включает фактические шины и взаимодействие с ПЛК.

## Общий запуск v05

1. Распаковать неизмененный v05 командой `python tools/v05_source.py ./work_v05`. Утилита проверяет SHA-256 дистрибутива.
2. Если среда v05 еще не настроена, установить зависимости из оригинального `work_v05/KPX_HPD_Tester-master/requirements.txt` в отдельную Python среду. Для работы со штатным GUI нужны Qt зависимости из того же файла. Для регрессионной проверки можно использовать уже установленную научную среду v05. Основание и версии проверенного прогона приведены в TEST_REPORT.md.
3. Выбрать режим `--backend`, отдельный каталог результатов и при необходимости вывод всех сырых кадров.

```bash
python tools/run_v05.py --backend LEGACY --results-dir ./sim_legacy
python tools/run_v05.py --backend DIRECT_COMPAT --results-dir ./sim_compat --raw-dir ./frames_compat
python tools/run_v05.py --backend DIRECT_FAST --results-dir ./sim_fast --journal ./fast_journal.jsonl
python tools/test_offline.py --with-v05
```

Все три команды выше работают автономно. LEGACY использует исходный Emulator v05. DIRECT использует транспортный эмулятор Багет, профиль v2.00 и оригинальный слой настройки v05. Без `--full-plan` используется сокращенная демонстрационная сетка. Для запуска заданного плана v05 в модели применяется `--full-plan --mode <fast|full_single|full_all|statistical|neural|scurves|verification|semifull|allinclusive>`. Полученные SQLite открываются штатным анализом v05. Для доступных режимов и параметров выполнить `python tools/run_v05.py --help`.

Для автономного анализа имеющейся кампании выбрать отдельный каталог результатов и использовать `--mode analysis --source <каталог_кампании>`. Для возобновления прерванной автономной кампании `--resume-from` принимает существующий каталог кампании с тем же профилем, режимом и сеткой. Сигнатуры v05 защищают несовместимые SQLite от смешения источников. Режим анализа сохраняет решения v05 об экспорте и изначальном формате. Штатный v05 предоставляется в неизмененном архиве, его обычная работа в LEGACY через MGPDLab сохраняется. Опциональный путь `--legacy-live` делегирует тому же штатному коду только при выбранном LEGACY, полном плане и заполненном файле согласования. Он не используется для диагностики или ускорения DIRECT.

## Снимок

```bash
python -m mgpd_direct example-snapshot ./fixture_map.json
python -m mgpd_direct inspect-snapshot ./fixture_map.json
python -m mgpd_direct import-stock-snapshot ./stock.cfg ./snapshot_from_stock.json
```

Пример помечен как синтетический. Входной JSON с полной картой содержит `chip_id`, `order`, `source`, `synthetic`, `words` и `sha256_words_le`. В `words` ровно 1024 числа в порядке r*32+c. Импорт по умолчанию требует сырое слово в каждой строке и отклоняет пропуски и повторы. Для штатного файла со смешанными строками используется флаг `--reconstruct-gui-fields`. Импорт `import-stock-payload` декодирует 4100 байт тела одной захваченной штатной записи CFG.

```bash
python -m mgpd_direct import-stock-snapshot ./stock.cfg ./snapshot_from_gui.json --reconstruct-gui-fields
python -m mgpd_direct import-stock-payload ./stock_cfg_payload.bin ./snapshot_from_payload.json
python -m mgpd_direct inspect-fclk
```

Оба источника описывают конкретный сохраненный образ. Актуальность образа в ASIC и отсутствие последующих изменений подтверждаются перед допуском записи.

## Дополнительный расчет v2.01

```bash
python -m mgpd_direct inspect-burst --periods 1000
```

Команда выводит требуемый аргумент TIME в идеальной модели, фиксированные интервалы из ELF и расчетное число периодов. Пустые поля `server_reported_estimate` и `hardware_confirmed_periods` показывают, что фактическое число фронтов в этой операции отсутствует. Команда не выполняет запросы к ПЛК. Подробности в CTRL_BURST_V201.md.

## Аппаратная приемка

Процедура после окончания FAST v01 приведена в [HARDWARE_ACCEPTANCE_GUIDE.md](../../hardware/HARDWARE_ACCEPTANCE_GUIDE.md). Команда `hardware` выполняет ровно один разрешенный этап. Образец профиля `config/hardware_profile.example.json` подготовлен с отключенным допуском. Для перехода требуется профиль с зафиксированным согласованием оператора, квитанция предыдущего этапа и подтверждение состояния стенда после закрытия TCP. Квитанция и ссылка оператора имеют разное назначение. Ранее совместимая команда `identify` выполняет диагностику r01 и не создает квитанцию r02. Любая ошибка сеанса, включая `identify`, фиксирует метку восстановления.

Для поэтапной приемки и измерений r03 использовать [COMMISSION_R03.md](../r03/COMMISSION_R03.md). Формат экспорта полной карты и проверка SPI-образа приведены в [STOCK_EXPORT.md](../../hardware/STOCK_EXPORT.md). Команда `sequence-plan` выводит разрешения, которые потребует выбранный план, без подключения к стенду.
