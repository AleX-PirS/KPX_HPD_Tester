"""CLI commands shared by the Windows and Linux commissioning instructions."""
from dataclasses import asdict
from pathlib import Path

from .commission import CHAIN, Commission
from .probes import FEATURES
from .sequence_plan import CANDIDATE_25_5, REFERENCE_CLOCKS, SequencePlan


def register(commands):
    parser = commands.add_parser('commission', help='prepare, run and review one acceptance stage')
    parser.add_argument('--work', type=Path, required=True)
    actions = parser.add_subparsers(dest='operation', required=True)
    init = actions.add_parser('init')
    init.add_argument('--bench', type=Path, required=True)
    source = actions.add_parser('import-matrix')
    source.add_argument('source', type=Path)
    source.add_argument('--kind', required=True, choices=('gui', 'payload'))
    source.add_argument('--compare-payload', type=Path)
    actions.add_parser('status')
    for name in ('profile', 'run'):
        command = actions.add_parser(name)
        command.add_argument('stage', choices=(*CHAIN, 'trial', 'campaign', *(() if name == 'run' else ('probe', 'adaptive'))))
        command.add_argument('--recovery-note', type=Path)
        if name == 'run':
            command.add_argument('--authorize', required=True)
            command.add_argument('--plan', type=Path)
            command.add_argument('--trial-note', type=Path)
    review = actions.add_parser('review')
    review.add_argument('--decision', choices=('pass', 'fail'), required=True)
    review.add_argument('--observation', type=Path, required=True)
    review.add_argument('--reference', required=True)
    review.add_argument('--accept-probe', choices=FEATURES)
    probe = actions.add_parser('probe')
    probe.add_argument('--signal-evidence', type=Path, help='primary stock evidence for the known response')
    probe.add_argument('feature', choices=FEATURES)
    probe.add_argument('--authorize', required=True)
    grant = actions.add_parser('grant')
    grant.add_argument('capability')
    grant.add_argument('--evidence', type=Path, required=True)
    grant.add_argument('--reference', required=True)
    grant.add_argument('--attest-measured', action='store_true')
    grant.add_argument('--codes', default='', help='comma-separated codes or inclusive range, e.g. 16,31 or 400-750')
    plan = commands.add_parser('sequence-plan', help='inspect a plan and its required permissions offline')
    plan.add_argument('path', type=Path, nargs='?')
    wizard = commands.add_parser('wizard', help='interactive bench commissioning')
    wizard.add_argument('--work', type=Path, required=True)


def _codes(text):
    result = set()
    for token in text.split(',') if text else ():
        first, sep, last = token.partition('-')
        a, b = int(first), int(last) if sep else int(first)
        if not 0 <= a <= b <= 1023:
            raise ValueError('invalid code range')
        result.update(range(a, b+1))
    return result


def run(args):
    if args.command == 'wizard':
        from .wizard import run_wizard
        return run_wizard(args.work)
    if args.command == 'sequence-plan':
        if args.path is None:
            return dict(reference=asdict(REFERENCE_CLOCKS), candidate_25_5=asdict(CANDIDATE_25_5),
                        candidate_capability=f'clock:{CANDIDATE_25_5.digest}', candidate_accepted=False)
        plan = SequencePlan.load(args.path)
        return dict(plan=asdict(plan), requested_capabilities=sorted(plan.capabilities), code_requests=plan.code_requests)
    if args.operation == 'init':
        return Commission.initialize(args.work, args.bench).status()
    work = Commission(args.work)
    if args.operation == 'import-matrix':
        return work.import_matrix(args.source, args.kind, compare_payload=args.compare_payload)
    if args.operation == 'profile':
        return work.profile(args.stage, recovery_note=args.recovery_note)
    if args.operation == 'run':
        return work.run(args.stage, authorize=args.authorize, plan_path=args.plan,
                        trial_note=args.trial_note, recovery_note=args.recovery_note)
    if args.operation == 'review':
        return work.review(args.observation, decision=args.decision, reference=args.reference,
                           accepted_probe=args.accept_probe)
    if args.operation == 'probe':
        return work.run_probe(args.feature, authorize=args.authorize, signal_evidence=args.signal_evidence)
    if args.operation == 'grant':
        return work.grant(args.capability, args.evidence, reference=args.reference,
                          attest_measured=args.attest_measured, codes=_codes(args.codes))
    return work.status()
