"""MGPDLab adapter that restores an adopted complete image and keeps NIISI words."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from ipaddress import IPv4Address

from calibration_campaign.backend import READ_ERROR, open_stand
from mgpd import MGPDClient
from calibration_campaign.hardware_owner import physical_owner
from calibration_campaign.interfaces import LegacyBackend, StopAdapter, StopRequested
from calibration_campaign.storage import digest, utc, write_json
from comparator_characterization.hardware import build_standard_characterization_pixel_configs
from mgpd_direct.matrix import OWNED_COLUMN
from mgpd_direct.protocol import SafetyError
from mgpd_direct.registers import CHIP_ID, CHIP_ID_VALUE, DCR, DL_MASK, DL_OFFSET, ICR, KIPIX, KIPIX_DACS, OMR, Status, stand_omr_matches
from mgpd_direct.sequence_plan import DACS
from .session import SHUTTER_US, UNCERTAIN


def read_block(client,start,length):
    data=[client.read_byte(start+i) for i in range(length)]
    if None in data:
        raise IOError(f"MGPDLab не подтвердил чтение с адреса 0x{start:04X}")
    return bytes(data)


def read_profile(client):
    if int.from_bytes(read_block(client,CHIP_ID.address,4),"little")!=CHIP_ID_VALUE:
        raise SafetyError("LEGACY: не подтвержден ASIC C0FFEE02")
    omr=int.from_bytes(read_block(client,OMR.address,OMR.size),"little")
    state=Status(int.from_bytes(read_block(client,ICR.address,4),"little"))
    if not stand_omr_matches(omr) or not state.shutter_wait_empty:
        raise SafetyError("LEGACY: нужны штатный OMR, POL=0 и пустые FIFO в SHUTTER_WAIT")
    dcr=read_block(client,DCR.address,DCR.size)
    if dcr[DL_OFFSET]&DL_MASK!=16:
        raise SafetyError("LEGACY: установите DL=16 в MGPDLab")
    kipix=read_block(client,KIPIX.address,KIPIX.size)
    return dict(pol=0,dac_code_dl=16,dcr_sha256=sha256(dcr).hexdigest(),
                kipix_image=kipix.hex(),omr=f"{omr:012X}")


def compare_registers(client,stock):
    current=read_profile(client)
    if current["pol"]!=stock["pol"] or current["dac_code_dl"]!=stock.get("dac_code_dl",16):
        raise SafetyError("LEGACY: отличается POL или DL")
    if current["dcr_sha256"]!=stock["dcr_sha256"]:
        raise SafetyError("LEGACY: DCR отличается от проверенного рабочего профиля")
    if current["kipix_image"]!=stock["kipix_image"]:
        raise SafetyError("LEGACY: отличается исходная конфигурация KIPIX")


def read_legacy_reference(ipv4, working, *, timeout=10.0):
    """Read the initial profile through the local official MGPDLab API."""
    ipv4=str(IPv4Address(ipv4))
    with physical_owner(legacy=True), MGPDClient(timeout=timeout,auto_retry_commands=False,
                                                auto_enable_kipix=False) as client:
        profile=read_profile(client)
    profile.update(ipv4=ipv4,matrix_sha256=working.matrix.digest,source="local_mgpdlab_registers")
    profile["profile"]=digest(profile)
    return profile


def halves(snapshot):
    foreign, owned = {}, {}
    for i,word in enumerate(snapshot.words):
        row,column=divmod(i,32)
        (foreign if column<OWNED_COLUMN else owned)[(row,column)]=word
    return foreign,owned


def initialize_native(native,snapshot,pixels,*,fclk_mhz,measurement_fclk_mhz,eo_overrides):
    """Reuse MGPDLab commits, masking and write/read checks with a fixed unowned half."""
    if set(eo_overrides)!={"DAC_CMP_VB5","DAC_CMP_BIAS_LSB","DAC_CMP_BIAS_LSB_TR"}:
        raise SafetyError("Неизвестный набор параметров штатной конфигурации")
    native.validate_pixels(pixels)
    if not native.client.set_fclk(fclk_mhz):
        raise IOError("MGPDLab не подтвердил FCLK")
    for key,value in eo_overrides.items():
        if not native.cfg.set_data(key,value) or native.cfg.get_data(key)!=value:
            raise IOError(f"MGPDLab не подтвердил {key}")
    foreign,_=halves(snapshot)
    native._zeroed_matrix.set_pixels(foreign)
    preset=build_standard_characterization_pixel_configs(digital_counting_enabled=False)
    native.matrix.set_owned_half(next(iter(preset.values())))
    native._current_pixel_configs=dict(preset)
    baseline={p:native._base_pixel_configs[p] for p in pixels}
    native.restore_pixel_configs(baseline,commit=True,commit_context="v06.3 LEGACY MIFI")
    native._main_fclk_mhz=fclk_mhz
    native._measurement_fclk_mhz=measurement_fclk_mhz
    native._initialization_fclk_mhz=fclk_mhz
    native._global_field_state.update(eo_overrides)
    native._standard_initialization_complete=True
    return dict(matrix_sha256=snapshot.digest,preserved_niisi_words=len(foreign),
                matrix_readback=False,eo_overrides=eo_overrides)


def restore_native(native,snapshot,stock):
    if not native.safe_for_pixel_cleanup:
        raise SafetyError("Состояние LEGACY после ошибки не подтверждено")
    client=native.client
    native.shot_executor.return_to_idle(client)
    raw=bytes.fromhex(stock["kipix_image"])
    current=read_block(client,KIPIX.address,KIPIX.size)
    allowed={KIPIX_DACS[name]+offset for name in (*DACS,"DAC_CMP_VB5") for offset in (0,1)}
    for offset,(before,after) in enumerate(zip(current,raw)):
        if before==after:
            continue
        if KIPIX.address+offset not in allowed:
            raise SafetyError("LEGACY: изменились защищенные поля KIPIX")
        if not client.write_byte(after,KIPIX.address+offset):
            raise IOError("MGPDLab не подтвердил восстановление KIPIX")
    foreign,owned=halves(snapshot)
    native._zeroed_matrix.set_pixels(foreign)
    native.matrix.set_pixels(owned)
    if not client.write_pixel_cfg_to_chip():
        raise IOError("MGPDLab не подтвердил рабочую конфигурацию матрицы")
    compare_registers(client,stock)
    native._standard_initialization_complete=False


class CompleteLegacyFrames(StopAdapter):
    def acquire(self,*args,**kwargs):
        frame=super().acquire(*args,**kwargs)
        if ((frame.flags & READ_ERROR)!=0).any():
            raise ConnectionError("LEGACY: неполный набор запрошенных пикселей")
        return frame


class SnapshotLegacy:
    kind="hardware_mgpdlab_v063"

    def __init__(self, *, working, stock, stop, leases=None):
        self.working,self.stock,self.stop=working,stock,stop
        self.leases=Path(leases) if leases else Path.home()/".mgpd-direct-r02"
        if working.matrix.digest!=stock["matrix_sha256"] or stock["pol"]!=0 or stock["dac_code_dl"]!=16:
            raise SafetyError("Нужен проверенный общий профиль POL=0, DL=16 и той же матрицы")

    @property
    def hardware_profile(self):
        return dict(LegacyBackend(SHUTTER_US,0,16,True).hardware_profile,
                    driver="MGPDLab_v2.05_v063",matrix_sha256=self.working.matrix.digest,
                    matrix_readback=False,niisi_policy="preserve_all_selected_profile_words",snapshot=self.stock)

    @property
    def hardware_signature(self):
        return digest(self.hardware_profile)

    @contextmanager
    def open(self,prepared,settings,limits,**opts):
        if settings.exposure_us!=SHUTTER_US:
            raise ValueError("LEGACY: установите Auto 10000 мкс")
        prepared=dict(prepared, config=replace(prepared["config"], main_fclk_mhz=100, measurement_fclk_mhz=5))
        with physical_owner(legacy=True),open_stand(
                prepared,settings,limits,auto_enable_kipix=False,**opts) as stand:
            native=stand.native
            try:
                compare_registers(native.client,self.stock)
            except BaseException:
                native._upo_state_uncertain=True
                raise
            marker=self.leases/f'{self.stock["ipv4"]}.unverified.json'
            native._contains_transport_error=lambda _:False
            touched=False

            def init(pixels,**options):
                nonlocal touched
                if not touched:
                    record=dict(schema=UNCERTAIN,profile=self.stock["profile"],pins=self.stock.get("pins"),
                                source="LEGACY",state="in_progress",utc=utc())
                    if self.stock.get("source")=="local_mgpdlab_registers":
                        record.update(source="LEGACY_LOCAL",matrix_sha256=self.stock["matrix_sha256"],
                                      dcr_sha256=self.stock["dcr_sha256"],
                                      kipix_sha256=sha256(bytes.fromhex(self.stock["kipix_image"])).hexdigest())
                    write_json(marker,record)
                    touched=True
                    if not native.client.enable_kipix_control():
                        raise IOError("MGPDLab не подтвердил активацию KIPIX")
                return initialize_native(native,self.working.matrix,pixels,**options)

            native.initialize_standard_configuration=init
            try:
                yield CompleteLegacyFrames(stand,self.stop,self.kind)
            except StopRequested:
                if touched:
                    try:
                        restore_native(native,self.working.matrix,self.stock)
                        marker.unlink()
                    except Exception:
                        native._upo_state_uncertain=True
                        raise
                raise
            except BaseException:
                native._upo_state_uncertain=True
                raise
            else:
                if touched:
                    try:
                        restore_native(native,self.working.matrix,self.stock)
                        marker.unlink()
                    except Exception:
                        native._upo_state_uncertain=True
                        raise
