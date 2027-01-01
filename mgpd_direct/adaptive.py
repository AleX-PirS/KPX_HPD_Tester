"""Physical v05 backend. The vendor package supplies the entire scientific loop."""
from dataclasses import asdict, replace
from pathlib import Path
import json
from threading import RLock

from .engine import Journal
from .matrix import MIFI_FIELDS, OWNED_COLUMN
from .protocol import SafetyError
from .registers import KIPIX_DACS, dac_fields
from .sequence import SequenceEngine
from .sequence_plan import BIAS, DACS, NUM_FIELDS, digest_json, kipix_target

# PMUX2 v8 table 12, v05 STANDARD_CHARACTERIZATION_PIXEL_FIELDS,
# enforce_disabled_pixel and program_scurve_pixel_configuration.
PIXEL_POLICY = {'GAIN': {4, 10}, 'SHT': {2}, 'MASK': {0, 1}, 'SH_EN': {0},
                'TST_EN': {0, 1}, 'BUF_NEN': {1}}
EXACT_FIELDS = {**PIXEL_POLICY, **{name: set(range(32)) for name in NUM_FIELDS}}


class StopRequested(RuntimeError):
    """Cooperative stop at the owner boundary, before any command for the next shot."""


def require_code(grants, capability, code):
    if code not in grants.get(capability, ()):
        raise SafetyError(f'unapproved code {code} for {capability}')


def pixel_policy(grants):
    def allowed(baseline, target):
        if not target.preserves_other_half(baseline):
            return False
        for i, (old, new) in enumerate(zip(baseline.words, target.words)):
            if i % 32 < OWNED_COLUMN or new == old:
                continue
            for name, (lsb, width) in MIFI_FIELDS.items():
                mask = ((1 << width) - 1) << lsb
                if not (old ^ new) & mask:
                    continue
                code = (new & mask) >> lsb
                csa_gain = name == 'GAIN' and code in grants.get('csa:gain', ())
                if name == 'GAIN' and not csa_gain and code == 10 and new & ((1 << 8) | (1 << 10)):
                    raise SafetyError('GAIN=10 belongs only to the disabled v05 preset')
                if not csa_gain and code not in EXACT_FIELDS[name]:
                    raise SafetyError(f'v05 pixel field {name} has unsupported code {code}')
                require_code(grants, f'{"num" if name in NUM_FIELDS else "pixel"}:{name}', code)
        return True
    return allowed


def source_identity(profile, snapshot, baseline, options, *, simulation=False):
    data = dict(ipv4=profile.ipv4, revision=profile.adapter_revision, snapshot=snapshot.digest,
                firmware=profile.server_version, niisi_policy=profile.niisi_policy, kipix=baseline.hex(),
                stock_icr_profile=profile.stock_icr_profile(), dcr=profile.dcr_hex.lower(),
                options=asdict(options))
    domain = 'local_baget_simulation' if simulation else 'baget_v200_direct'
    return f'{domain}_{digest_json(data)[:24]}'


def verify_resume(path, source):
    doc = json.loads((Path(path)/'metadata'/'campaign.json').read_text(encoding='utf-8'))
    if doc.get('source') != source or doc.get('software_version') not in ('v05', 'v06'):
        raise SafetyError('resume requires a compatible KPX campaign with this exact physical identity and transport profile')
    return doc


def adaptive_driver(*, settings, limits, mode, source, grants, stop=None, resume=None, maps=None,
                    currents=None, monitor=None):
    """Create a driver for the new session. Imports use the unchanged unpacked v05."""
    from calibration_campaign import execute
    from calibration_campaign.reference import REFERENCE_OPTIONS
    from calibration_campaign.settings import CURRENTS, V04_OPTIONS, V05_OPTIONS, prepare

    if resume is not None:
        doc = verify_resume(resume, source)
        if doc.get('mode') != mode:
            raise SafetyError('resume requires the same v05 measurement mode')
        prior = doc['config']
        restored = {key: prior[key] for key in (*REFERENCE_OPTIONS, *V04_OPTIONS, *V05_OPTIONS,
                                                'legacy_protocol', 'resume_v04', 'single_comparator') if key in prior}
        if 'scurve_amplitudes_mv' in prior:
            restored['scurve_amplitudes_mv'] = tuple(prior['scurve_amplitudes_mv'])
        settings = replace(settings, **restored)
    if maps is not None:
        verify_resume(maps, source)
    settings = replace(settings, mode=mode, resume=False)
    settings.validate()
    limits.validate()
    prepared = prepare(settings, limits)
    def drive(engine, out):
        adapter = make_adapter(engine, out, prepared, settings, limits, source, grants,
                               stop=None if stop is None else Path(stop).exists)
        try:
            result = execute(mode, config=settings, limits=limits, backend=adapter,
                             currents=CURRENTS if currents is None else currents,
                             resume_from=resume, source_path=maps, monitor=monitor)
        except StopRequested:
            return dict(adaptive=dict(source=source, status='stopped_at_point_boundary',
                                      frames_returned=adapter.completed))
        return dict(adaptive=dict(source=source, status='v05_complete',
                                  path=str(result), frames_returned=adapter.completed))

    return drive


def make_adapter(engine, out, prepared, settings, limits, source, grants, *, stop=None):
    """Use the guarded physical adapter from one caller-owned r04 sequence."""
    from .v05_adapter import DirectAdapter, _DirectConfigClient, _DirectNative

    active = tuple(p for p in limits.pixels if p not in prepared['masked'])
    if not active:
        raise ValueError('no active MIFI pixels remain in the v05 plan')

    class PhysicalClient(_DirectConfigClient):
        @property
        def last_command_trace(self):
            return {'source': source, 'phase': self.engine.phase,
                    'connection_generation': self.connection_generation}

        def write_pixel_cfg_to_chip(self):
            self.engine.stage(self.pending)
            if not self.engine.link.matrix_policy(self.engine.snapshot, self.engine.staged):
                raise SafetyError('v05 request would change the NIISI half')
            self.engine._set_frequency(self.engine.plan.clocks.configure)
            self.engine.commit()
            self.pending.clear()
            return True

    class FieldWriter:
        def __init__(self, engine):
            self.engine = engine

        def set_data(self, name, value):
            self.engine.program_dac(name, value)
            return True

    class PhysicalNative(_DirectNative):
        def __init__(self, client, **kwargs):
            super().__init__(client, **kwargs)
            self.cfg = FieldWriter(client.engine)

    class PhysicalAdapter(DirectAdapter):
        client_type = PhysicalClient
        native_type = PhysicalNative

        def __init__(self, engine, journal):
            super().__init__(engine, prepared, settings, limits)
            self.sleep = self.wait_for_scientific_settling
            self.point_journal = journal
            self.completed = 0
            self.owner_lock = RLock()

        def transport_source(self, engine):
            return source

        def wait_for_scientific_settling(self, seconds):
            with self.engine.profiler.measure('v05:scientific_settling'):
                self.engine.clock.sleep(seconds)

        def configure_csa(self, mode, gain, fields):
            from dataclasses import replace
            with self.owner_lock:
                if not self.settings.csa_scan or gain not in self.settings.csa_gain_codes:
                    raise SafetyError("GAIN outside selected CSA campaign")
                self.csa_condition = (mode, gain, dict(fields))
                changed = self.mode != mode
                self.configure(*mode, self.prep["upper"][mode[0]])
                if not changed:
                    self._apply_csa_condition(gain, fields)

        def _apply_csa_condition(self, gain, fields):
            self.engine.set_csa_fields(fields)
            self.native.program_scurve_pixel_configuration(
                self.limits.pixels, gain_map={p: gain for p in self.pixels},
                active_injection_pixels=(), tile_mode="tile_crosstalk")
            from dataclasses import replace
            self.limits = replace(self.limits, gain=gain)
            self.tile = ()
            self.sleep(self.limits.mode_settle_s)

        def configure(self, comparator, current, upper):
            changed = self.mode != (comparator, current)
            super().configure(comparator, current, upper)
            condition = getattr(self, "csa_condition", None)
            if changed and condition is not None and condition[0] == (comparator, current):
                self._apply_csa_condition(condition[1], condition[2])

        def acquire(self, mode, upper, trim, code, pixels, **options):
            with self.owner_lock:
                if stop is not None and stop():
                    error = StopRequested('operator stop at confirmed acquisition boundary')
                    error.campaign_lost_shot = dict(shutter_dispatched=False, origin=self.engine.origin)
                    raise error
                self.engine.point = self.completed + 1
                with self.engine.profiler.measure('v05:stand_acquire'):
                    frame = super().acquire(mode, upper, trim, code, pixels, **options)
                self.completed += 1
                self.point_journal.append(dict(attempt_id=frame.details['attempt_id'], ordinal=self.completed,
                    comparator=mode[0], bias_lsb=int(mode[1]), global_code=int(code),
                    amplitude=options.get('amplitude'), stimulus=options.get('signal', False),
                    tile_size=len(options.get('tile', ())), selected_pixels=len(pixels),
                    matrix_sha256=frame.details['configuration_sha256'], source=self.kind))
                return frame

        def _read_selected(self, pixels, request, spec):
            current = self.engine.expected_kipix
            self.engine.apply_kipix(expected=current, target=current)
            return super()._read_selected(pixels, request, spec)

    def attach():
        if not isinstance(engine, SequenceEngine):
            raise SafetyError('physical adapter requires the guarded Baget transport')
        if source.startswith('local_baget_simulation_'):
            engine.origin = 'SIMULATED_BAGET'
        base_policy = pixel_policy(grants)
        masked = tuple(prepared.get("hardware_bad_pixels", prepared["masked"]))
        def masked_policy(baseline, target):
            if any(target.words[r*32+c] & ((1<<8)|(1<<10)) for c,r in masked):
                raise SafetyError("Masked pixel cannot enable MASK or TST_EN")
            return base_policy(baseline,target)
        engine.link.matrix_policy = masked_policy

        def program_dac(name, code, *, trim=None):
            current = engine.expected_kipix
            if name == 'DAC_CMP_VB5':
                offset = KIPIX_DACS[name] - 0x8000
                already, _ = dac_fields(*current[offset:offset+2])
                if code != 700 or code != already or trim is not None:
                    raise SafetyError('physical v05 requires CMP_VB5=700 already set by stock')
                return
            if name not in DACS or trim is not None and (name != BIAS or trim != 3):
                raise SafetyError('unapproved v05 DAC field or TR operation')
            require_code(grants, f'dac:{name}', code)
            engine.apply_kipix(expected=current, target=kipix_target(current, {name: code},
                allow_intermediate=bool(settings.version8 and getattr(engine,"production_profile",False))))

        engine.program_dac = program_dac
        return PhysicalAdapter(engine, Journal(out/'points.jsonl', profiler=engine.profiler))

    return attach()
