"""v7.5c normal operator path. Historical qualification tools are not used here.
Only the existing, functionally verified v2.00 CFG transaction is retained;
this is not evidence that the server memory defect has been repaired.
"""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sqlite3
import EO_cfg
from pixel_matrix import PixelConfigCodec, PX_DEFAULT_FIELD_VALUES
from calibration_campaign.storage import read_json, utc, write_json
from mgpd_direct.kpx import Controls
from mgpd_direct.matrix import MatrixSnapshot
from mgpd_direct.protocol import SafetyError, Opcode, SpiClocks
from mgpd_direct.registers import KIPIX, KIPIX_ENABLE, dac_fields
from mgpd_direct.sequence_plan import BIAS, ClockPlan, RunOptions
from mgpd_direct.adaptive import pixel_policy
from mgpd_direct.acceptance import _pins_idle, _check_stable_pins
from .session import (QuickOwner, QuickEngine, QuickLink, WorkingMatrix, live_read,
                      require_working_idle, same_registers, SHUTTER_IDLE, UNCERTAIN,
                      CFG_BLOCKED, VB5)

FIXED_CLOCKS = ClockPlan(configure=25, exposure=25, readout=25, standby=25,
                         sclk=SpiClocks(5,5,5), registers=25)
STANDARD_COMPAT = RunOptions(clocks=FIXED_CLOCKS)
STANDARD_FAST = RunOptions(clocks=FIXED_CLOCKS, mode='DIRECT_FAST', skip_reload=True,
                           omit_500ms=True, omit_50ms=True, hold_fclk=True)
NOISE_US = 2000
SIGNAL_US = 10000


def production_options(settings=None):
    if settings is None or not settings.version8:
        return STANDARD_COMPAT, STANDARD_FAST
    settings.validate()
    s,f=settings.clock_sclk_mhz,settings.clock_fclk_mhz
    clocks=ClockPlan(configure=f,exposure=f,readout=f,standby=f,
                     sclk=SpiClocks(s,s,s),registers=f)
    from dataclasses import replace
    return replace(STANDARD_COMPAT,clocks=clocks),replace(STANDARD_FAST,clocks=clocks)


def controls(settings=None):
    return Controls(0, EO_cfg.DAC_code_DL, settings.exposure_us if settings is not None else SIGNAL_US)


def working_matrix(masked=()):
    # PX_MASK=1 enables digital counting, as verified in spatial tests.
    from comparator_characterization.pixel_masks import enforce_disabled_pixel, normalize_bad_pixel_map
    masked=set(normalize_bad_pixel_map(masked))
    raw=PixelConfigCodec().pack()
    disabled=enforce_disabled_pixel(raw)
    snapshot=MatrixSnapshot(tuple(0 if col<16 else disabled if (col,row) in masked else raw for row in range(32) for col in range(32)),
                            'EO_cfg + pixel_matrix; NIISI zero; v7.5c',False)
    return WorkingMatrix(snapshot,dict(origin='programmatic_defaults', niisi_policy='zero_512_words',
        pixel_fields=dict(PX_DEFAULT_FIELD_VALUES),masked_pixels=sorted(masked),applied_state_verified=False))


def standard_kipix(live):
    """Set documented EO fields, preserve reserved bits in live bytes."""
    if len(live)!=KIPIX.size:
        raise ValueError('KIPIX image must contain 60 bytes')
    regs={KIPIX.address+i:v for i,v in enumerate(live)}
    for name,value in EO_cfg.DEFAULT_FIELD_VALUES.items():
        EO_cfg._pack_field(regs,name,value)
    return bytes(regs[KIPIX.address+i] for i in range(KIPIX.size))


class ProductionLink(QuickLink):
    @property
    def probe_sclk(self):
        return self.plan.clocks.sclk
    standard_image=None

    def _permits(self,packet):
        # Read-only identification at the same SCLK as the production session.
        if not self.write_permitted and packet.startswith(b'SPI READ '):
            suffix=f'FRQ {self.probe_sclk.registers} MHz\r\n'.encode()
            if not packet.endswith(suffix):
                return False
            return super()._permits(packet[:-len(suffix)]+b'FRQ 1 MHz\r\n')
        # Only the exact bytes of the freshly prepared, documented EO image
        # are admitted for initialisation. Normal scientific writes still use
        # the previous restricted DAC/NUM rules.
        if self.standard_image is not None and self.kipix_transaction is not None and self.write_permitted:
            address,value=self.kipix_transaction
            offset=address-KIPIX.address
            if 0<=offset<KIPIX.size:
                expected=f'SPI WRITE CMD 18 ADDR {address} SIZE 1 FRQ {self.plan.clocks.sclk.registers} MHz\r\n'.encode()+bytes((value,))
                if packet==expected:
                    return self.last_icr in (0x01550000,0x01550200) and value==self.standard_image[offset]
        return super()._permits(packet)


class ProductionEngine(QuickEngine):
    production_profile=True

    def switch_options(self,plan):
        if plan.clocks!=self.link.plan.clocks or plan.group_i2c:
            raise SafetyError('SCLK/FCLK cannot change within a physical session')
        return super().switch_options(plan)

    def _set_frequency(self,mhz,*,require_write=False):
        if mhz!=self.link.plan.clocks.configure:
            raise SafetyError('v7.5c: frequency switching is disabled')
        # Set the bank once even in COMPAT, do not reprogram an unchanged bank.
        return super()._set_frequency(mhz,require_write=False)

    def authorize_exposure(self,duration_us):
        if duration_us not in getattr(self.link,"production_exposures",(NOISE_US,SIGNAL_US)):
            raise SafetyError('Exposure not in the authorized session profile')
        return super().authorize_exposure(duration_us)

    def initialize_eo(self):
        self._manual_idle()
        current=self.transport.spi_read(Opcode.READ_ARRAY,KIPIX.address,KIPIX.size)
        if self.expected_kipix is not None and current!=self.expected_kipix:
            raise SafetyError('KIPIX changed outside the owning session')
        target=standard_kipix(current)
        if not self.kipix_activated:
            self._write_kipix_verified_policy(KIPIX_ENABLE,0xA5)
            self.kipix_activated=True
        self.link.standard_image=target
        try:
            for i,(old,new) in enumerate(zip(current,target)):
                if old!=new:
                    self._write_kipix_verified_policy(KIPIX.address+i,new)
        finally:
            self.link.standard_image=None
        if self.transport.spi_read(Opcode.READ_ARRAY,KIPIX.address,KIPIX.size)!=target:
            raise SafetyError('EO standard KIPIX readback mismatch')
        self.expected_kipix=target
        self.point_kipix=sha256(target).hexdigest()
        self._record('standard_eo_verified',kipix_hex=target.hex())
        return target

    def set_csa_fields(self, fields):
        domains = getattr(self, "csa_domains", {})
        if not domains or set(fields) != set(domains) or any(type(v) is not int or v not in domains[k] for k,v in fields.items()):
            raise SafetyError("CSA field outside explicitly selected session domains")
        self._manual_idle()
        current=self.transport.spi_read(Opcode.READ_ARRAY,KIPIX.address,KIPIX.size)
        if current!=self.expected_kipix:
            raise SafetyError("CSA KIPIX changed outside the session")
        regs={KIPIX.address+i:v for i,v in enumerate(current)}
        for name,value in fields.items():
            EO_cfg._pack_field(regs,name,value)
        target=bytes(regs[KIPIX.address+i] for i in range(KIPIX.size))
        if target==current:
            return
        self.link.standard_image=target
        try:
            for i,(old,new) in enumerate(zip(current,target)):
                if old!=new:
                    self._write_kipix_verified_policy(KIPIX.address+i,new)
        finally:
            self.link.standard_image=None
        if self.transport.spi_read(Opcode.READ_ARRAY,KIPIX.address,KIPIX.size)!=target:
            raise SafetyError("CSA KIPIX readback mismatch")
        self.expected_kipix=target
        self.point_kipix=sha256(target).hexdigest()
        self._record("csa_fields_verified",fields=fields,kipix_hex=target.hex())

    def acquire(self,*,stimulus=False,duration_us=SIGNAL_US):
        # Every request carries its own actual exposure; no change to nominal
        # PWM count for a 10 ms injection or its matching background.
        self.authorize_exposure(duration_us)
        return super().acquire(stimulus=stimulus,duration_us=duration_us)


class ProductionOwner(QuickOwner):
    link_type=ProductionLink
    user_profiles_editable=True
    initial_plan=STANDARD_COMPAT

    def __init__(self,*,ipv4,stop=None,logs=None,leases=None,selected_vendor=None,clock=None,settings=None):
        import time
        self.settings=settings
        self.initial_plan,self.fast_plan=production_options(settings)
        self.signal_us=settings.exposure_us if settings is not None else SIGNAL_US
        self.noise_us=settings.noise_exposure_us if settings is not None else NOISE_US
        self.version="v10.2" if settings is not None and settings.version8 else "v7.6c"
        from calibration_campaign.settings import effective_bad_pixels
        self.masked_pixels=effective_bad_pixels(settings) if settings is not None and settings.version8 else ()
        super().__init__(ipv4=ipv4,working=working_matrix(self.masked_pixels),stop=stop,logs=logs,leases=leases,
                         selected_vendor=selected_vendor,clock=clock or time,enable_stock_cfg=True)
        if settings is not None and settings.version8:
            settings.validate()
            # Capability is restricted to the explicitly selected current codes.
            self._grants[f"dac:{BIAS}"]=tuple(settings.current_codes)
            if settings.csa_scan:
                self._grants["csa:gain"]=tuple(settings.csa_gain_codes)
                self._grants["pixel:GAIN"]=tuple(sorted(set(settings.csa_gain_codes)|{4,10}))
        self._options=self.fast_plan

    def _start_writes(self,link,profiler,journal):
        if self._engine is not None:
            return self._engine
        live,kipix=live_read(link,profiler)
        require_working_idle(live)
        if not same_registers(live,self._diagnosis) or kipix!=self._stock_kipix:
            raise SafetyError('Live registers changed after identification')
        if not link.matrix_transfer_available:
            raise SafetyError(CFG_BLOCKED)
        # An interrupted operation is not silently discarded. Keep evidence and
        # replace the marker only after a fresh, successful physical idle check.
        if self._marker.exists():
            write_json(self._out/'previous_uncertain.json',read_json(self._marker))
        pins=live['pins'].copy()
        def idle(actual):
            _pins_idle(actual,SHUTTER_IDLE)
            _check_stable_pins(actual,pins)
        write_json(self._marker,dict(schema=UNCERTAIN,profile=self._stock,pins=pins,
            state='standard_initialization_in_progress',started=utc(),evidence_dir=str(self._out)))
        self._tracked=True
        link.production_exposures=(self.noise_us,self.signal_us)
        link.dcr=self._stock_dcr
        base_policy=pixel_policy(self._grants)
        def masked_policy(baseline,target):
            # Reject any request enabling counting or injection for masked cells.
            if any(target.words[r*32+c] & ((1<<8)|(1<<10)) for c,r in self.masked_pixels):
                raise SafetyError("Masked pixel cannot enable MASK or TST_EN")
            return base_policy(baseline,target)
        link.matrix_policy=masked_policy
        link.write_permitted=True
        engine=ProductionEngine(link,self.clock,journal,self._out,plan=self.initial_plan,
            profiler=profiler,snapshot=self.working.matrix,dcr=self._stock_dcr,
            assert_idle_pins=idle,accepted_pins=pins,reset_preserves_init=None,
            config_enable_before_cfg=None,config_enable_after_cfg=None,
            vb5_original=dac_fields(kipix[VB5],kipix[VB5+1])[0])
        engine.csa_domains=dict(self.settings.csa_dac_domains) if self.settings is not None and self.settings.csa_scan else {}
        engine.connect()
        engine.expected_kipix=kipix
        self._engine=engine
        engine._set_frequency(self.initial_plan.clocks.configure)
        self._standardize(engine)
        return engine

    def _standardize(self,engine):
        engine.switch_options(self.initial_plan)
        engine._set_frequency(self.initial_plan.clocks.configure)
        engine.set_manual_polarity(0)
        engine.staged=engine.snapshot
        engine.set_manual_dl(EO_cfg.DAC_code_DL)
        engine.initialize_eo()
        # Reinitialise standard image if necessary, not the former GUI CFG.
        engine.commit()
        engine.authorize_exposure(self.signal_us)
        engine._manual_idle()
        live,kipix=live_read(engine.link,engine.profiler)
        status=require_working_idle(live)
        if (not status.idle_ready or kipix!=engine.expected_kipix or
            bytes.fromhex(live['dcr_hex'])!=engine.dcr or live['pins']['POL']!=0 or
            engine.installed_digest!=engine.snapshot.digest):
            raise SafetyError('Standard initialization not verified')
        self._standard_kipix=kipix
        self._standard_dcr=engine.dcr
        write_json(self._out/'standard_profile.json',dict(version=self.version,
            user_profile_sha256={name:sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest() for name in ("EO_cfg.py","pixel_matrix.py")},
            eo_fields=dict(EO_cfg.DEFAULT_FIELD_VALUES),pixel_fields=dict(PX_DEFAULT_FIELD_VALUES),
            masked_pixels=self.masked_pixels,
            dac_code_dl=EO_cfg.DAC_code_DL,noise_us=self.noise_us,signal_us=self.signal_us,
            clocks=asdict(self.initial_plan.clocks),matrix=engine.snapshot.document(),live=live,
            kipix_hex=kipix.hex(),matrix_readback=False,server_memory_fix_verified=False))

    def _restore_measurement(self,engine):
        # Do not restore the former analog values; the standard is authoritative.
        previous=engine.plan
        self._standardize(engine)
        engine.switch_options(previous)

    def _finish_stock(self,engine):
        self._standardize(engine)
        live,kipix=live_read(engine.link,engine.profiler)
        write_json(self._out/'after.json',dict(live,kipix_hex=kipix.hex(),standard=True,
            selected_matrix_sha256=engine.snapshot.digest,matrix_readback=False))

    def apply(self,requested,options=None):
        options=options or self._options
        if requested!=controls(self.settings) or options not in (self.initial_plan,self.fast_plan):
            raise SafetyError('Use the fixed v7.5c standard; edit EO_cfg for standard DL')
        with self._manual():
            def apply_on_thread(engine):
                if engine is None:
                    engine=self._start_writes(self._link,self._profiler,self._journal)
                else:
                    self._standardize(engine)
                engine.switch_options(options)
                return dict(backend=options.mode,kpx=self.version,driver='MGPD_DIRECT_'+self.version,
                    chip_id='C0FFEE02',server=engine.server.build,shutter_us=self.signal_us,
                    noise_shutter_us=self.noise_us,pol=0,dac_code_dl=EO_cfg.DAC_code_DL,
                    clocks=asdict(self.initial_plan.clocks),fclk_measured_mhz=None,
                    config_sha256=dict(matrix=engine.snapshot.digest,
                        kipix=sha256(engine.expected_kipix).hexdigest(),dcr=sha256(engine.dcr).hexdigest(),contract=self._contract),
                    exposure_source='baget_v200_timed_shutter_command_split_noise_signal',
                    optimizations=options.optimizations,niisi_policy='zero_512_words',
                    standard_fields=dict(EO_cfg.DEFAULT_FIELD_VALUES),pixel_fields=dict(PX_DEFAULT_FIELD_VALUES),
                    snapshot_sha256=engine.snapshot.digest,working_matrix_origin='programmatic_defaults',
                    masked_pixels=self.masked_pixels,
                    active_matrix_readback=False,cfg_transport='stock_v200_4100',server_memory_fix_verified=False)
            self._config=self._call(apply_on_thread)
            self._options=options
            write_json(self._out/'profile.json',self._config)
            return deepcopy(self._config)

    def failure_details(self,error,phase):
        report=super().failure_details(error,phase)
        report["next_action"]="Закройте сеанс. При новом подключении будет проверен физический FSM. Стандартная инициализация разрешена только при штатном idle; при нештатном состоянии выясните причину, не принуждайте запись."
        import traceback
        storage_trace=any("calibration_campaign/storage.py" in f.filename.replace("\\","/") for f in traceback.extract_tb(error.__traceback__))
        if isinstance(error, sqlite3.Error) or (isinstance(error, OSError) and error.filename) or (storage_trace and isinstance(error,(TypeError,ValueError))):
            report.update(operation="campaign_storage", error_category="storage",
                expected="Успешное сохранение данных на диске (последний обмен ПЛК приведен только для контекста)",
                next_action="Проверьте доступ к файлам, свободное место и закройте сеанс. "
                            "После устранения причины продолжите ту же кампанию; штатные проверки FSM обязательны.")
        return report

    def control_frame(self):
        # Manual control/background capture is not a S-curve background.
        from .check import brief
        from calibration_campaign.settings import PIXELS
        with self._manual():
            if self._config is None:
                raise SafetyError('Apply standard first')
            def capture(engine):
                engine.point='manual_background'
                frame=engine.acquire(duration_us=self.signal_us,stimulus=False)
                self._completed_frames+=1
                return dict(attempt_id=frame.metadata['attempt_id'],channels=brief(frame,PIXELS),waiting_after_frame=True)
            return self._call(capture)
