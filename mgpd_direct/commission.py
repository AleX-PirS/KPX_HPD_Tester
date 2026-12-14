"""One local workspace for r03 commissioning and explicitly approved runs."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile

from .acceptance import BenchProfile, Stage, _json_file, run_stage
from .adaptive import PIXEL_POLICY, source_identity
from .matrix import MatrixSnapshot, OWNED_COLUMN
from .protocol import SafetyError
from .registers import dac_fields
from .sequence import run_sequence
from .sequence_plan import BIAS, BIAS_CODES, DACS, NUM_FIELDS, OPTIMIZATIONS, RunOptions, SequencePlan
from .snapshot import import_stock_payload, reconstruct_stock_export
from .probes import drive_probe

CHAIN = tuple(stage.value for stage in Stage) + ('baseline',)
_OFFLINE_PROFILE_FIELDS = {'operation', 'snapshot_sha256', 'previous_sha256', 'previous_post_close_reference'}
_RUN_NAME = re.compile(r'^\d{6}-(diagnose|configure|clock|background|signal|baseline|trial|campaign|probe|adaptive)$')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    digest = sha256()
    with path.open('rb') as data:
        for chunk in iter(lambda: data.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _complete(path):
    result = _read(path)
    if (result.get('outcome') != 'completed' or result.get('origin') != 'BAGET_DIRECT'
            or result.get('stage') != path.parent.name.partition('-')[2]):
        raise SafetyError('the preceding attempt requires recovery or has an invalid receipt')
    return result


def _attachment(path, destination):
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError('recorded evidence must be a nonempty file')
    copyfile(path, destination)
    return dict(name=path.name, file=destination.name, sha256=_sha(destination))


def _file_reference(path):
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError('recorded evidence must be a nonempty file')
    return f'{path.name} SHA-256={_sha(path)}'


class Commission:
    def __init__(self, path):
        self.path = Path(path)
        self.settings = self.path/'bench.json'
        self.runs = self.path/'runs'
        self.map_path = self.path/'matrix.json'
        self.capabilities = self.path/'capabilities'
        if not self.settings.is_file():
            raise ValueError('initialize the commissioning workspace first')

    @classmethod
    def initialize(cls, path, template):
        return cls.from_settings(path, _read(Path(template)))

    @classmethod
    def from_settings(cls, path, settings):
        if not isinstance(settings, dict):
            raise ValueError('bench settings must be a JSON object')
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        (path/'runs').mkdir()
        (path/'capabilities').mkdir()
        _json_file(path/'bench.json', {key: value for key, value in settings.items() if key not in _OFFLINE_PROFILE_FIELDS})
        return cls(path)

    def import_matrix(self, source, kind, *, compare_payload=None):
        if self.map_path.exists() or any(run.name.endswith('-configure') for run in self._attempts()):
            raise SafetyError('matrix is frozen in this workspace; use a new workspace for a different source')
        if kind == 'gui':
            snapshot, summary = reconstruct_stock_export(source)
        elif kind == 'payload':
            snapshot = import_stock_payload(source)
            summary = dict(origin='STOCK_SPI_CFG', source_sha256=_sha(Path(source)), applied_state_verified=False)
        else:
            raise ValueError('choose GUI export or SPI payload')
        if compare_payload is not None:
            other = import_stock_payload(compare_payload)
            differences = [(index//32, index%32) for index,(a,b) in enumerate(zip(snapshot.words, other.words)) if a != b]
            if differences:
                raise SafetyError(f'{len(differences)} GUI/payload word differences; first row/column {differences[0]}')
            summary['matched_payload_sha256'] = _sha(Path(compare_payload))
            copyfile(compare_payload, self.path/'stock_comparison.payload')
        summary.update(matrix_sha256=snapshot.digest, pixels=1024, niisi_nonzero=sum(
            word != 0 for index, word in enumerate(snapshot.words) if index%32 < OWNED_COLUMN))
        copyfile(source, self.path/'stock_input.raw')
        if _sha(self.path/'stock_input.raw') != summary['source_sha256']:
            raise SafetyError('source changed during matrix import')
        _json_file(self.path/'matrix_import.json', summary)
        _json_file(self.map_path, snapshot.document())
        return summary

    def _attempts(self):
        return sorted(path for path in self.runs.iterdir() if path.is_dir() and _RUN_NAME.fullmatch(path.name))

    def _verify_review(self, run):
        receipt = run/'result.json'
        result = _complete(receipt)
        review = _read(run/'review.json') if (run/'review.json').is_file() else {}
        if (review.get('decision') != 'pass' or review.get('result_sha256') != _sha(receipt)
                or review.get('observation_sha256') != _sha(run/'post_close.raw')):
            raise SafetyError('the preceding result needs a positive post-close review with primary evidence')
        return result, receipt

    def review(self, evidence, *, decision, reference, accepted_probe=None):
        attempts = self._attempts()
        if not attempts or decision not in ('pass', 'fail') or not reference.strip():
            raise ValueError('last run, decision and review description required')
        run = attempts[-1]
        if (run/'review.json').exists():
            raise SafetyError('review is already recorded')
        result = _complete(run/'result.json')
        if accepted_probe is not None and (decision != 'pass' or result['stage'] != 'probe'
                or result.get('probe', {}).get('feature') != accepted_probe
                or len(result.get('probe', {}).get('frames', ())) != 4):
            raise SafetyError('probe approval must name the exact positively reviewed four-frame experiment')
        if accepted_probe in ('25_5', 'sclk_5') and not result['probe'].get('positive_in_both_arms'):
            raise SafetyError('clock approval requires a positive known-signal frame in both arms')
        observation = _attachment(evidence, run/'post_close.raw')
        record = dict(decision=decision, reference=reference, result_sha256=_sha(run/'result.json'),
                      observation_sha256=observation['sha256'], observation_file=observation['name'],
                      operator=result['operator'], accepted_probe=accepted_probe)
        _json_file(run/'review.json', record)
        return record

    def _baseline(self):
        attempts = self._attempts()
        for run in reversed(attempts):
            if run.name.endswith('-diagnose'):
                break
            if run.name.endswith('-baseline'):
                result, receipt = self._verify_review(run)
                baseline = bytes.fromhex(result.get('kipix_hex', ''))
                if len(baseline) != 60:
                    raise SafetyError('baseline must contain all 60 KIPIX bytes')
                return baseline, _sha(receipt), run
        raise SafetyError('a reviewed KIPIX baseline capture is required')

    def _grants(self):
        _, baseline_id, baseline_run = self._baseline()
        grants = {}
        for run in self._attempts():
            if run <= baseline_run or run.name.partition('-')[2] not in ('trial', 'probe'):
                continue
            try:
                result, _ = self._verify_review(run)
            except (OSError, SafetyError):
                continue
            key = result.get('qualification')
            probe = result.get('probe', {})
            review = _read(run/'review.json')
            if (probe and review.get('accepted_probe') == probe.get('feature')
                    and (probe['feature'] not in ('25_5','sclk_5') or probe.get('positive_in_both_arms'))):
                key = probe['capability']
            if key:
                grants.setdefault(key, set()).update(result.get('qualification_codes', ()))
        for path in self.capabilities.glob('*/grant.json'):
            grant = _read(path)
            if grant.get('baseline_sha256') == baseline_id and grant.get('evidence_sha256') == _sha(path.parent/'observation.raw'):
                grants.setdefault(grant['capability'], set()).update(grant['codes'])
        return grants

    def grant(self, capability, evidence, *, reference, attest_measured, codes=()):
        if attest_measured is not True or not reference.strip():
            raise SafetyError('external qualification requires explicit attestation and measured evidence')
        attempts = self._attempts()
        if not attempts:
            raise SafetyError('the base DIRECT_COMPAT acceptance is pending')
        self._verify_review(attempts[-1])
        _, baseline_id, _ = self._baseline()
        prefix, _, name = capability.partition(':')
        codes = sorted(set(codes))
        if prefix == 'dac' and name in DACS:
            valid = bool(codes) and all(0 <= code <= 1023 for code in codes)
            if name == BIAS:
                valid = valid and set(codes) <= BIAS_CODES
        elif prefix == 'num' and name in NUM_FIELDS:
            valid = bool(codes) and all(0 <= code <= 31 for code in codes)
        elif prefix == 'pixel' and name in PIXEL_POLICY:
            valid = bool(codes) and set(codes) <= PIXEL_POLICY[name]
        elif capability == 'gpio:POL':
            valid = bool(codes) and set(codes) <= {0, 1}
        elif capability == 'dcr:DL':
            valid = bool(codes) and all(0 <= code <= 63 for code in codes)
        elif capability == 'shutter:duration_us':
            valid = bool(codes) and all(1 <= code <= 1_000_000 for code in codes)
        else:
            valid = not codes and (capability == 'kipix:latch' or prefix == 'fast' and name in OPTIMIZATIONS
                                   or prefix == 'clock' and re.fullmatch(r'[0-9a-f]{64}', name))
        if not valid:
            raise ValueError('unknown capability or invalid measured code coverage')
        prefix = f'{baseline_id[:12]}-{capability.replace(":", "-")}-'
        version = len(list(self.capabilities.glob(prefix+'*'))) + 1
        directory = self.capabilities/f'{prefix}{version:04d}'
        directory.mkdir(exist_ok=False)
        evidence_file = _attachment(evidence, directory/'observation.raw')
        record = dict(capability=capability, codes=codes, baseline_sha256=baseline_id,
                      evidence_sha256=evidence_file['sha256'], evidence_name=evidence_file['name'], reference=reference)
        _json_file(directory/'grant.json', record)
        return record

    def status(self):
        attempts = self._attempts()
        result = dict(next=['diagnose'], attempts=len(attempts), matrix_imported=self.map_path.is_file())
        if not attempts:
            return result
        latest = attempts[-1]
        result['latest'] = latest.name
        try:
            _complete(latest/'result.json')
        except (OSError, SafetyError):
            result['recovery_required'] = True
            return result
        if not (latest/'review.json').exists():
            return {**result, 'next': ['review']}
        if _read(latest/'review.json').get('decision') != 'pass':
            return {**result, 'recovery_required': True}
        accepted, _ = self._verify_review(latest)
        stage = accepted['stage']
        result['next'] = [CHAIN[CHAIN.index(stage)+1]] if stage in CHAIN[:-1] else ['trial', 'campaign']
        if stage in ('baseline', 'trial', 'campaign', 'probe', 'adaptive'):
            result['grants'] = {key: sorted(value) for key, value in self._grants().items()}
            if 'sequence' in result['grants']:
                result['next'] += ['probe', 'adaptive']
        return result

    def _inputs(self, stage, *, recovery_note=None):
        status = self.status()
        if stage not in status['next'] and not (stage == 'diagnose' and recovery_note is not None):
            raise SafetyError(f'expected one of {status["next"]}')
        settings = _read(self.settings)
        settings = {key: value for key, value in settings.items() if key not in _OFFLINE_PROFILE_FIELDS}
        snapshot = None if stage == 'diagnose' else MatrixSnapshot.from_json(self.map_path)
        previous = None
        if stage == 'diagnose' and recovery_note is not None:
            settings['recovery_reference'] = _file_reference(recovery_note)
        if status.get('recovery_required') and recovery_note is None:
            raise SafetyError('record local operator recovery before starting diagnosis again')
        settings.update(operation=stage if stage in CHAIN[:-1] else 'signal')
        if snapshot is not None:
            previous_run = self._attempts()[-1]
            previous_result, previous = self._verify_review(previous_run)
            settings.update(snapshot_sha256=snapshot.digest, previous_sha256=_sha(previous),
                            previous_post_close_reference=f'{previous_run.name}/post_close.raw')
            for field, measured in [('dcr_hex', previous_result['dcr_hex']), ('shutter_idle', previous_result['pins'].get('SHTR'))]:
                if settings.get(field) in (None, ''):
                    settings[field] = measured
        try:
            return BenchProfile(**settings), snapshot, previous
        except TypeError as error:
            raise ValueError(f'invalid workspace bench settings: {error}') from error

    def profile(self, stage, *, recovery_note=None):
        profile, _, _ = self._inputs(stage, recovery_note=recovery_note)
        return asdict(profile)

    def run(self, stage, *, authorize, plan_path=None, trial_note=None, recovery_note=None, state_root=None):
        if authorize != stage:
            raise SafetyError('explicit matching authorization for a single physical run is required')
        profile, snapshot, previous = self._inputs(stage, recovery_note=recovery_note)
        output = self.runs/f'{len(self._attempts())+1:06d}-{stage}'
        if recovery_note is not None:
            _attachment(recovery_note, self.path/f'{output.name}.recovery.raw')
        if stage in CHAIN[:-1]:
            if plan_path is not None or trial_note is not None:
                raise ValueError('only sequential operations take a measurement plan or trial evidence')
            return run_stage(profile, Stage(stage), authorize, output,
                             snapshot=snapshot, previous=previous, state_root=state_root)
        plan = None if plan_path is None else SequencePlan.load(plan_path)
        baseline = None if plan is None else self._baseline()[0]
        grants = self._grants() if stage == 'campaign' else None
        trial_reference = '' if trial_note is None else _file_reference(trial_note)
        if trial_note is not None:
            _attachment(trial_note, self.path/f'{output.name}.trial.raw')
        return run_sequence(profile, stage, authorize, snapshot=snapshot, previous=previous, evidence_dir=output,
                            baseline=baseline, plan=plan, grants=grants, trial_reference=trial_reference,
                            state_root=state_root)

    def run_probe(self, feature, *, authorize, state_root=None, signal_evidence=None):
        evidence = None if signal_evidence is None else _file_reference(Path(signal_evidence))
        if evidence is not None:
            snapshot = MatrixSnapshot.from_json(self.map_path)
            if not any((word & 0x500) == 0x500 for i,word in enumerate(snapshot.words) if i%32 >= OWNED_COLUMN):
                raise SafetyError('known response requires an accepted MIFI injection mask')
        return self._run_driver('probe', authorize, RunOptions(),
                                lambda *_: drive_probe(feature,known_signal=evidence is not None),
                                metadata={'feature': feature, 'signal_evidence': evidence},state_root=state_root)

    def run_adaptive(self, *, authorize, options, factory, state_root=None, simulation=False, metadata=None):
        return self._run_driver('adaptive', authorize, options, factory, state_root=state_root, metadata=metadata,
                                simulation=simulation)

    def _run_driver(self, stage, authorized, options, factory, *, state_root=None, metadata=None, simulation=False):
        if stage != authorized:
            raise SafetyError('explicit matching authorization for this session is required')
        profile, snapshot, previous = self._inputs(stage)
        output = self.runs/f'{len(self._attempts())+1:06d}-{stage}'
        baseline = self._baseline()[0]
        if stage == 'adaptive' and (dac_fields(*baseline[0x16:0x18])[0] != 700
                                   or dac_fields(*baseline[0x14:0x16])[1] != 3):
            raise SafetyError('stock v05 baseline must already have CMP_VB5=700 and CMP_BIAS_LSB_TR=3')
        grants = self._grants()
        missing = options.capabilities - grants.keys()
        if missing:
            raise SafetyError('unapproved acquisition options: ' + ', '.join(sorted(missing)))
        source = source_identity(profile, snapshot, baseline, options, simulation=simulation)
        driver = factory(source, grants)
        return run_sequence(profile, stage, authorized, snapshot=snapshot, previous=previous,
                            evidence_dir=output, baseline=baseline, plan=options, grants=grants,
                            driver=driver, run_metadata=metadata or {'source': source}, state_root=state_root)
