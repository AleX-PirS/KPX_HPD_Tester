"""Offline operation and explicitly authorized staged DIRECT_COMPAT acceptance."""
import argparse
import json
from pathlib import Path

from .acceptance import BenchProfile, Stage, run_stage
from . import commission_cli
from .engine import Journal, MeasurementEngine, Mode
from .fclk_analysis import analyze_bank
from .matrix import Counter, MatrixSnapshot, update_mifi
from .physical import ReadOnlyProfile, identify
from .protocol import ProtocolError, SafetyError
from .pwm_v201 import ideal_burst_report
from .simulator import fixture_snapshot
from .snapshot import import_stock_export, import_stock_payload, reconstruct_stock_export


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command')
    demo = commands.add_parser('demo', help='run an in-memory acquisition')
    demo.add_argument('--mode', choices=['DIRECT_COMPAT', 'DIRECT_FAST'], default='DIRECT_COMPAT')
    demo.add_argument('--frames', type=int, default=2)
    demo.add_argument('--output', type=Path, help='new directory for complete raw buffers and journal')
    sample = commands.add_parser('example-snapshot', help='write a clearly labeled synthetic full matrix')
    sample.add_argument('path', type=Path)
    check = commands.add_parser('inspect-snapshot', help='validate full matrix and print its digest')
    check.add_argument('path', type=Path)
    acquire_map = commands.add_parser('import-stock-snapshot', help='validate an MGPDLab text export with 1024 raw words')
    acquire_map.add_argument('source', type=Path)
    acquire_map.add_argument('destination', type=Path)
    acquire_map.add_argument('--reconstruct-gui-fields', action='store_true',
                             help='reconstruct the GUI file image, active hardware state remains unverified')
    captured_map = commands.add_parser('import-stock-payload', help='decode a captured stock SIZE 4100 CFG payload')
    captured_map.add_argument('source', type=Path)
    captured_map.add_argument('destination', type=Path)
    burst = commands.add_parser('inspect-burst', help='calculate the ideal v2.01 timed CTRL sequence offline')
    burst.add_argument('--periods', type=int, default=1000)
    live = commands.add_parser('identify', help='physical read-only diagnostics under an accepted profile')
    live.add_argument('--profile', type=Path, required=True)
    live.add_argument('--authorize-read-only', action='store_true')
    hardware = commands.add_parser('hardware', help='perform one authorized DIRECT_COMPAT acceptance stage')
    hardware.add_argument('stage', choices=[stage.value for stage in Stage])
    hardware.add_argument('--authorize', required=True, choices=[stage.value for stage in Stage])
    hardware.add_argument('--profile', type=Path, required=True)
    hardware.add_argument('--output', type=Path, required=True)
    hardware.add_argument('--snapshot', type=Path)
    hardware.add_argument('--previous', type=Path)
    fclk = commands.add_parser('inspect-fclk', help='decode stock FCLK banks without accessing hardware')
    fclk.add_argument('--banks', nargs='+', type=int, choices=(5, 25, 100), default=(5, 100))
    commission_cli.register(commands)
    args = cli.parse_args(['demo'] if argv == [] else argv)
    if args.command is None:
        return main(['demo'])
    try:
        if args.command in ('commission', 'sequence-plan', 'wizard'):
            print(json.dumps(commission_cli.run(args), indent=2, ensure_ascii=False))
        elif args.command == 'identify':
            data = identify(ReadOnlyProfile.load(args.profile), authorized=args.authorize_read_only)
            print(json.dumps(data, indent=2))
        elif args.command == 'hardware':
            profile = BenchProfile.load(args.profile)
            snapshot = None if args.snapshot is None else MatrixSnapshot.from_json(args.snapshot)
            data = run_stage(profile, args.stage, args.authorize, args.output, snapshot=snapshot, previous=args.previous)
            print(json.dumps(data, indent=2, ensure_ascii=False))
        elif args.command == 'example-snapshot':
            with args.path.open('x', encoding='utf-8') as stream:
                json.dump(fixture_snapshot().document(), stream, ensure_ascii=False, indent=2)
        elif args.command == 'import-stock-snapshot':
            if args.reconstruct_gui_fields:
                snapshot, report = reconstruct_stock_export(args.source)
                print(json.dumps(report, indent=2))
            else:
                snapshot = import_stock_export(args.source)
            with args.destination.open('x', encoding='utf-8') as stream:
                json.dump(snapshot.document(), stream, ensure_ascii=False, indent=2)
        elif args.command == 'import-stock-payload':
            snapshot = import_stock_payload(args.source)
            with args.destination.open('x', encoding='utf-8') as stream:
                json.dump(snapshot.document(), stream, ensure_ascii=False, indent=2)
        elif args.command == 'inspect-snapshot':
            snapshot = MatrixSnapshot.from_json(args.path)
            print(json.dumps({'source': snapshot.source, 'synthetic': snapshot.synthetic, 'sha256': snapshot.digest}))
        elif args.command == 'inspect-burst':
            print(json.dumps(ideal_burst_report(args.periods), indent=2))
        elif args.command == 'inspect-fclk':
            print(json.dumps([analyze_bank(mhz) for mhz in args.banks], indent=2))
        else:
            if not 1 <= args.frames <= 100:
                cli.error('--frames must be in 1..100')
            if args.output is not None:
                args.output.mkdir(parents=True, exist_ok=False)
            journal = None if args.output is None else Journal(args.output / 'journal.jsonl')
            engine = MeasurementEngine(Mode(args.mode), journal=journal, raw_directory=args.output).connect()
            try:
                engine.stage({(0, 16): update_mifi(engine.snapshot.words[16], TST_EN=1)})
                for _ in range(args.frames):
                    frame = engine.acquire(stimulus=True)
                    print(json.dumps({**frame.metadata, 'low_0_16': frame.raw(Counter.LOW, 0, 16)}, sort_keys=True))
            finally:
                engine.close()
    except (OSError, EOFError, ValueError, SafetyError, ProtocolError) as error:
        cli.exit(1, f'{error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
