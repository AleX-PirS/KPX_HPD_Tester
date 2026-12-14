"""v05 launch shim. The packaged project and its normal entry points are untouched."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

from offline_guard import assert_offline
from v05_source import ROOT, EXPECTED_ROOT, unpack


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--backend', choices=('LEGACY', 'DIRECT_COMPAT', 'DIRECT_FAST'), default='DIRECT_COMPAT')
    cli.add_argument('--v05-dir', type=Path, default=ROOT / 'work_v05')
    cli.add_argument('--mode', choices=('fast', 'full_single', 'full_all', 'statistical', 'neural',
                                      'scurves', 'verification', 'semifull', 'allinclusive', 'analysis'), default='full_single')
    cli.add_argument('--results-dir', type=Path, required=True)
    cli.add_argument('--resume-from', type=Path)
    cli.add_argument('--source', type=Path)
    cli.add_argument('--full-plan', action='store_true', help='use v05 production grid for simulation')
    cli.add_argument('--legacy-live', action='store_true', help='delegate to original LEGACY acquisition')
    cli.add_argument('--legacy-authorization', type=Path, help='approved LEGACY profile after FAST is complete')
    cli.add_argument('--journal', type=Path)
    cli.add_argument('--raw-dir', type=Path)
    args = cli.parse_args()
    if args.legacy_live and (args.backend != 'LEGACY' or args.legacy_authorization is None or not args.full_plan):
        cli.error('LEGACY hardware requires explicit legacy selection, authorization and full plan')
    if args.legacy_live:
        import json
        doc = json.loads(args.legacy_authorization.read_text(encoding='utf-8'))
        if (doc.get('stage') != 'LEGACY_AUTHORIZED' or doc.get('campaign_finished') is not True
                or doc.get('competing_client_closed') is not True or doc.get('stock_settings_verified') is not True
                or (doc.get('chip_id'), doc.get('windows_upo'), doc.get('baget')) != ('C0FFEE02', '2.05', '2.00')
                or not doc.get('approval_reference') or not doc.get('operator')):
            cli.error('LEGACY authorization is incomplete')
    else:
        assert_offline()
    v05 = args.v05_dir.resolve() / EXPECTED_ROOT
    if not v05.exists():
        v05 = unpack(args.v05_dir)
    sys.path[0:0] = [str(ROOT), str(v05)]
    from calibration_campaign import execute
    from calibration_campaign.backend import Emulator
    from calibration_campaign.settings import CURRENTS, Limits, Settings, prepare
    from mgpd_direct.engine import Journal, MeasurementEngine
    from mgpd_direct.v05_adapter import DirectAdapter

    settings = replace(Settings.from_user(), results_dir=str(args.results_dir), enable_live_gui=False)
    if not args.full_plan:
        if args.mode not in ('full_single', 'analysis'):
            cli.error('use --full-plan for this campaign mode')
        settings = replace(settings, reference_global_code_min=560, reference_global_code_max=568,
                           reference_policy='refresh', noise_profile='bounded', chip_id='SIMULATED_R01',
                           generate_plots=False, preview_figures=False, export_analysis_archive=False)
        limits = Limits(pixels=((16, 0), (31, 31)), globals=tuple(range(560, 569)), trims=(0, 16, 31),
                        pilot_points=3, query_points=3, verify_points=3, signal_points=3)
        # At 300 the original emulator deliberately invalidates pixel 1 at NUM=0.
        currents = (400,)
    else:
        limits, currents = Limits(), CURRENTS
    kwargs = dict(config=settings, limits=limits, currents=currents, resume_from=args.resume_from, source_path=args.source)
    if args.legacy_live or args.mode == 'analysis':
        result = execute(args.mode, **kwargs)
    else:
        prepared = prepare(settings, limits)
        if args.raw_dir is not None:
            args.raw_dir.mkdir(parents=True, exist_ok=True)
        if args.backend == 'LEGACY':
            backend = Emulator(prepared, settings, limits)
        else:
            engine = MeasurementEngine(args.backend, journal=Journal(args.journal), raw_directory=args.raw_dir)
            backend = DirectAdapter(engine, prepared, settings, limits)
        try:
            result = execute(args.mode, backend=backend, **kwargs)
        finally:
            if isinstance(backend, DirectAdapter):
                backend.close()
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
