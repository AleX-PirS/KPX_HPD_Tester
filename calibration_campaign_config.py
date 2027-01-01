"""Настройки запуска калибровочной кампании. Достаточно изменить этот файл."""

# fast: быстрые алгоритмы и контроль карт для всех 18 режимов.
# full_single: полные эталоны выбранного компаратора при всех шести токах.
# full_all: полные эталоны всех 18 режимов.
# statistical: статистические методы и абляции для выбранного компаратора.
# neural: четыре замороженные сети для выбранного компаратора, сравнение со статистикой.
# scurves: сигнальные измерения для сохраненных рабочих карт выбранного компаратора.
# verification: новые контрольные сканы сохраненных карт выбранного компаратора.
# semifull: быстрый цикл, эталоны выбранного компаратора при номинальном и оптимальном
#   токе, статистика, нейросети, контроль карт и выборочные S-кривые.
# allinclusive: полный цикл для всех 18 режимов, включая S-кривые.
# analysis: повторная обработка сохраненной кампании без подключения стенда.
MODE = "fast"

# CMP_B (AB), CMP_C (BC) или CMP_D (CD). В режимах всех компараторов
# не ограничивает список режимов. В semifull задает ветвь полных эталонов.
SINGLE_COMPARATOR = "CMP_D"

# reuse: брать совместимый полный эталон, отсутствующий сканировать.
# refresh: измерять новый эталон с продолжением той же кампании при сбое.
#   Предыдущий эталон остается актуальным до проверки и публикации нового.
# require: брать только совместимые завершенные эталоны. Недостающие
#   режимы перечисляются в сообщении, полный скан для них не запускается.
REFERENCE_POLICY = "refresh"

# Продолжать последний незавершенный запуск с той же конфигурацией.
# При False запуск получает новый каталог. Эталоны учитываются по своей политике.
RESUME = True

# Уникальная маркировка физического кристалла. Замените значение перед
# первой записью. Повторно используйте его только для того же кристалла.
CHIP_ID = "NO_SENSOR"
# None: results/calibration_campaign или RESULTS_DIR из действующего .env.
RESULTS_DIR = None
# None: автоматически. Для analysis/verification/scurves можно выбрать каталог
# исходной кампании по имени. В analysis поддерживается незавершенная кампания.
CAMPAIGN_ID = None

# v7.5c: DIRECT, fixed 5/25 MHz. Signal and matching background: 10 ms.
EXPOSURE_S = 0.010
NOISE_EXPOSURE_S = 0.002
FIXED_CLOCK_PROFILE = True
VOLTAGE_MODEL = "local_linear_21"
# Номинал пилота NUM=16. Для исторической уставки укажите 600.
NOMINAL_BIAS_LSB = 300
# Пауза между подтвержденной записью глобального ЦАП и экспозицией.
THRESHOLD_SETTLING_S = 0.001
FAST_REPEATS = 3
FULL_REPEATS = 2
VERIFICATION_REPEATS = 3
SCURVE_AMPLITUDES_MV = (80, 40, 20)
GENERATE_PLOTS = True
EXPORT_ANALYSIS_ARCHIVE = True

# Публикация промежуточного состояния каждые N контрольных точек. 0 отключает
# промежуточные сводки. Первичные кадры фиксируются независимо от этой опции.
PREVIEW_EVERY = 1
# True включает полный промежуточный расчет и графики в выбранных точках.
# False публикует только оперативную сводку. Итоговый анализ выполняется всегда.
PREVIEW_FIGURES = False
# Минимум свободного места для продолжения записи. 0 выключает порог.
# При срабатывании уже зафиксированные измерения доступны для продолжения.
MIN_FREE_MIB = 512
# Экспериментальная отправка только изменившихся слов при смене тайла.
# Условие активации - сверка MASK/TST_EN на том же УПО и кристалле.
# Для штатной кампании и продолжения v01 оставьте False.
EXPERIMENTAL_DELTA_TILES = False

# True принудительно извлекает параметры профилей из первичных кадров.
# Удобно для независимой сверки результатов анализа между версиями.
RECOMPUTE_PROFILES = False

# Основная шумовая сетка ADAPTIVE и BOUNDED с включительными границами.
# Полный диапазон с фиксированными повторами выбирается профилем strict.
REFERENCE_GLOBAL_CODE_MIN = 400
REFERENCE_GLOBAL_CODE_MAX = 750
REFERENCE_GLOBAL_CODE_STEP = 1
REFERENCE_TRIM_CODE_MIN = 0
REFERENCE_TRIM_CODE_MAX = 31
REFERENCE_REPEAT_POLICY = "adaptive_nonzero"
REFERENCE_EMPTY_REPEATS = 1
REFERENCE_NONZERO_REPEATS = 2
REFERENCE_ANCHOR_NUM = 16
REFERENCE_ANCHOR_EXPAND = True
REFERENCE_OTHER_TRIMS_EXPAND = False

# Независимый монитор. Закрытие окна не завершает измерительную кампанию.
ENABLE_LIVE_GUI = True
GUI_PROGRESS_UPDATE_S = 1.0
GUI_MATRIX_UPDATE_S = 3.0
GUI_ANALYSIS_UPDATE_S = 10.0
GUI_LOW_PRIORITY = True
GUI_WORKERS = 2
GUI_HEAVY_ANALYSIS = False


# Основной измерительный профиль. bounded воспроизводит схемы v03.
# strict включает полную сетку 0-1023 без завершения по пикселям.
MEASUREMENT_PROFILE = "adaptive"
# None наследует основной профиль. Укажите профиль только для данной процедуры.
NOISE_PROFILE = None
SCURVE_PROFILE = None
# Для Maj и счетных методов при адаптивной политике решение опирается на R0.
COUNT_REPEAT_POLICY = None

# После подтверждения формы исключается только чтение завершенного пикселя.
NOISE_INDIVIDUAL_PIXEL_COMPLETION = True
# Завершение всего скана после подтверждения формы у всех пикселей.
NOISE_EARLY_SCAN_TERMINATION = True
# Число последовательных нулевых точек и физический запас по LUT.
NOISE_TAIL_POINTS = 7
NOISE_GUARD_MV = 1.0
# Максимум дополнительных физических кадров при частичном чтении точки.
FRAME_RETRY_LIMIT = 1

# Физическая инжекция. Поддерживаются all, tile_2x2, tile_4x4 и tile_8x8.
INJECTION_PATTERN = "all"
# Поиск идет от 1023 к 0. В переходных областях шаг всегда 1.
SCURVE_SEARCH_STEP = 8
# Версия измерителя допускает прежнюю схему v04 для парного сравнения.
SCURVE_PROTOCOL = "v05"
# auto выбирает области по опорам. continuous уточняет весь интервал.
# separated сохраняет раздельные интервалы там, где есть устойчивые опоры.
SCURVE_DETAIL_STRATEGY = "auto"
SCURVE_FINE_MARGIN_COARSE_STEPS = 1
SCURVE_PLATEAU_POINTS = 2
# Промежуточный поиск однократный. Шаг подробного измерения всегда 1.
SCURVE_NOISE_SEARCH_STEP = 2
SCURVE_FINE_REPEATS = 2
# Третий и четвертый подробные отсчеты допускаются при локальном расхождении.
SCURVE_FINE_REPEATS_MAX = 4
SCURVE_CONTINUOUS_FALLBACK = True
# Разреженный контроль окрестностей центра, переходов, плато и нулей.
SCURVE_ADAPTIVE_BACKGROUND = True
# По окончании информативного интервала прекращается чтение пикселя.
SCURVE_INDIVIDUAL_PIXEL_COMPLETION = True

# Вычисления над уже подтвержденными данными и отдельный владелец УПО.
ENABLE_PIPELINE = True
COMPUTE_WORKERS = 4

# V8: стандартный состав, экспериментальные условия и режим методов.
VERSION8 = True
CLOCK_SCLK_MHZ = 10
CLOCK_FCLK_MHZ = 50
MODEL_MODE = "replay"
COMPARATORS = ("CMP_B", "CMP_C", "CMP_D")
CURRENT_CODES = (300,)
REUSE_SAVED_MAPS = False
SAMPLE_ID = "unspecified"
SENSOR_MATERIAL = "none"
SENSOR_BIAS_V = None
TEMPERATURE_C = None

# None: use BAD_PIXEL_MASK in .env (if present). Explicit physical (column,row)
# tuples override the file, e.g. ((17, 3), (29, 22)). GUI selection is saved in
# the campaign and is immutable during acquisition.
MASKED_PIXELS = None

# V9: durable chained SQLite transactions and conservative adaptive S-curve repeats.
SQLITE_CHAIN_COMMIT = True
SCURVE_QUALITY_REPEATS = True
# V10.2: preserve both detailed observations, adjacent at each threshold.
SCURVE_REPEAT_ORDER = "paired"  # passes restores V10.1 guarded policy
SCURVE_FIFO_REUSE = True  # persist complete FIFO; reuse only unused compatible signal observations
NOISE_START_POLICY = "coarse"  # full restores the exact dense reference start
JOINT_CALIBRATION = True
JOINT_TOLERANCE_MV = 2.0
JOINT_TARGET_MV = None  # None: maximize the number of usable whole channels.

# One bounded fresh connection after a pre-exposure timeout; idle gate remains mandatory.
AUTO_IDLE_RECOVERY = True

# Optional physical S-curves on the jointly selected NUM configuration (ALLINCLUSIVE).
JOINT_SIGNAL_VERIFICATION = False
