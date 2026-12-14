"""Console UI for the commissioning workflow. Every live action is opt-in."""
from dataclasses import asdict
import json
from pathlib import Path

from .acceptance import BenchProfile, _json_file
from .commission import CHAIN, Commission, _read
from .commission_cli import _codes
from .probes import FEATURES
from .protocol import ProtocolError, SafetyError

CHECKS = {
    'diagnose': 'Сверьте сборку, GPIO, OMR, ICR, DCR и состояние после закрытия.',
    'configure': 'Сверьте ICR/DCR/CFG, содержимое двух половин и возврат FSM в ожидание.',
    'clock': 'Подтвердите 5 и 100 МГц по осциллографу и итоговый банк 100 МГц.',
    'background': 'Сверьте SHUTTER, CTRL=0, три FIFO и штатный фон.',
    'signal': 'Сверьте форму и фронты CTRL и SHUTTER, FCLK и три канала с LEGACY.',
    'baseline': 'Сверьте 60 байт KIPIX со штатными настройками и состояние после закрытия.',
    'trial': 'Сверьте повторяемость кадров внутри одной сессии и восстановление состояния.',
    'probe': 'Сверьте осциллограмму и два кадра каждого плеча с эталоном. Проверьте восстановление.',
    'adaptive': 'Сверьте журнал с SQLite, исходную карту, KIPIX, питание и сигналы после закрытия.',
}


def campaign_command(work):
    print(f'python run_hardware_control.py --bench "{work.path.resolve()}" --backend DIRECT_COMPAT')


def ask(question):
    return input(question + ' ').strip().strip('"')


def consent(stage):
    return ask(f'Для выполнения на стенде введите {stage}. Enter возвращает в меню.') == stage


def evidence(question):
    path = Path(ask(question)).expanduser()
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'нужен непустой файл наблюдений {path}')
    return path


def initialize(work):
    print('Профиль Багет v2.00. Заполняйте после завершения FAST v01 и безопасной передачи стенда.')
    settings = BenchProfile(ask('IPv4 ПЛК'), '2.00', int(ask('Подтвержденная ревизия адаптера (0 или 1)')),
        '', ask('Оператор'), str(evidence('Файл согласования на работу со стендом')),
        ask('FAST v01 завершен? Введите ДА') == 'ДА', ask('Другой клиент отключен? Введите ДА') == 'ДА',
        str(evidence('Файл наблюдений передачи управления штатным клиентом')))
    return Commission.from_settings(work, asdict(settings))


def prepare_map(work):
    source = evidence('Файл ФАЙЛ НАСТРОЕК / Сохранить из УПО v2.05 или 4100 байт SPI payload')
    kind = ask('Тип файла gui или payload')
    other = ask('Второй SPI payload для побитовой сверки. Enter, если его нет')
    state = work.import_matrix(source, kind, compare_payload=other or None)
    print(json.dumps(state, ensure_ascii=False, indent=2))


def prepare_write_settings(work):
    settings = _read(work.settings)
    if settings.get('icr_and_trailer_reference'):
        return
    settings['snapshot_evidence'] = str(evidence('Файл подтверждения применения карты из импорта'))
    settings['icr_and_trailer_reference'] = str(evidence('Штатная трасса reset/ICR/DCR/CFG с хвостом'))
    settings['niisi_policy'] = ask('Политика НИИСИ preserve_confirmed_active или v05_zero_confirmed')
    for key, text in [('reset_preserves_init', 'ICR[9] после логического reset'),
                      ('config_enable_before_cfg', 'ICR[28] перед CFG'), ('config_enable_after_cfg', 'ICR[28] после CFG')]:
        observed = ask(f'{text} по совместимой штатной трассе (0 или 1)')
        if observed not in ('0','1'):
            raise ValueError('ожидается подтвержденное 0 или 1')
        settings[key] = observed == '1'
    settings['fclk_reference'] = str(evidence('Файл штатной трассы частоты'))
    settings['stimulus_reference'] = str(evidence('Файл штатной трассы CTRL и SHUTTER'))
    _json_file(work.settings, settings)


def run_wizard(work_path):
    work_path = Path(work_path)
    work = Commission(work_path) if work_path.exists() else initialize(work_path)
    while True:
        status = work.status()
        print(json.dumps(status, ensure_ascii=False, indent=2))
        print('Enter выбирает следующий этап. Дополнительно import, grant или q.')
        action = ask('Этап') or status['next'][0]
        if action == 'q':
            return work.status()
        try:
            if action == 'import':
                prepare_map(work)
            elif action == 'review':
                last = work._attempts()[-1]
                stage = last.name.partition('-')[2]
                print(CHECKS.get(stage, 'Сверьте первичные данные и состояние после закрытия.'))
                decision = ask('Решение pass или fail')
                measured = evidence('Файл фактических наблюдений после закрытия')
                accepted = None
                if stage == 'probe' and decision == 'pass':
                    feature = _read(last/'result.json')['probe']['feature']
                    confirmation = ask(f'Введите {feature} после проверки измерений двух плеч. Enter сохраняет только отчет.')
                    accepted = feature if confirmation == feature else None
                work.review(measured, decision=decision, reference=ask('Краткий вывод'), accepted_probe=accepted)
            elif action == 'grant':
                field = ask('Проверенное поле (например, pixel:TST_EN или dac:DAC_CMP_D)')
                codes = _codes(ask('Подтвержденные коды через запятую или диапазон'))
                measured = evidence('Файл фактических измерений')
                work.grant(field, measured, codes=codes, reference=ask('Область допуска'),
                           attest_measured=ask('Соответствие измерениям подтверждено? Введите ДА') == 'ДА')
            elif action == 'probe':
                feature = ask('Изолированный опыт ' + ', '.join(FEATURES))
                signal = ask('Путь к штатной записи известного отклика. Enter для фоновых кадров')
                if consent('probe'):
                    work.run_probe(feature, authorize='probe', signal_evidence=signal or None)
            elif action == 'trial':
                script = Path(__file__).resolve().parents[1]/'config'/'sequence.reference.example.json'
                primary = evidence('Файл штатных наблюдений эталонной последовательности')
                if consent('trial'):
                    work.run('trial', authorize='trial', plan_path=script, trial_note=primary)
            elif action == 'adaptive':
                if 'adaptive' not in status['next']:
                    raise SafetyError('сначала подтвердите штатную последовательность')
                campaign_command(work)
            elif action in CHAIN:
                recovery = None
                if status.get('recovery_required'):
                    recovery = evidence('Файл подтвержденного локального восстановления')
                    settings = _read(work.settings)
                    shutter = ask('Проверенный исходный уровень SHTR (0 или 1)')
                    if shutter not in ('0', '1'):
                        raise ValueError('нужен фактический уровень SHTR')
                    settings['shutter_idle'] = int(shutter)
                    _json_file(work.settings, settings)
                if action == 'configure':
                    if not work.map_path.exists():
                        prepare_map(work)
                    prepare_write_settings(work)
                if consent(action):
                    work.run(action, authorize=action, recovery_note=recovery)
            elif action == 'campaign':
                print('Указание adaptive запускает подготовку научной серии. Для фиксированного плана используйте commission run campaign.')
            else:
                print('Выберите один из показанных этапов.')
        except (ValueError, SafetyError, ProtocolError, OSError, EOFError) as error:
            print(f'Этап остановлен. {error}')
