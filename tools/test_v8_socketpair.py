import sys, types, tempfile, socket,time
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"mgpd_direct_tests"))
from test_v75c import ProductionPeer,fixture
from kpx_v063.production import ProductionOwner,controls,production_options,working_matrix
from calibration_campaign.settings import Settings,Limits,prepare
from mgpd_direct.protocol import SafetyError
from mgpd_direct.registers import KIPIX_DACS,dac_fields
from mgpd_direct.sequence_plan import BIAS
from dataclasses import replace
for speed in (10,5):
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)
        a,b=socket.socketpair(); c,d=socket.socketpair()
        peer=ProductionPeer(b,d,'')
        thread=Thread(target=peer.serve,daemon=True);thread.start()
        clock=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
        s=replace(Settings.from_user(),clock_sclk_mhz=speed,clock_fclk_mhz=speed*5,current_codes=(150,300,550))
        owner=ProductionOwner(ipv4="10.3.69.106",logs=p/"logs",leases=p/"state",clock=clock,settings=s)
        ctl=fixture.FragmentedControl(a);ctl.family=socket.AF_INET
        try:
            with patch("socket.create_connection",side_effect=[ctl,c]) as dial,patch("mgpd_direct.sequence.time",clock):
                owner.connect()
                cfg=owner.apply(controls(s),production_options(s)[1])
                assert cfg['clocks']['configure']==speed*5
                limits=Limits(pixels=((16,0),(17,0)))
                prep=prepare(s,limits)
                with owner.backend().open(prep,s,limits) as stand:
                    for current,signal,amp,trim in [(150,False,None,16),(300,True,0,20),(550,False,0,20),(550,False,None,31)]:
                        frame=stand.acquire(('CMP_D',current),prep['upper']['CMP_D'],(trim,trim),575,limits.pixels,signal=signal,amplitude=amp,tile=limits.pixels if amp is not None else ())
                        assert frame.details['exposure_s']==(.002 if amp is None else .010)
                        off=KIPIX_DACS[BIAS]-0x8000
                        assert dac_fields(*peer.kipix[off:off+2])==(current,3)
                owner.close()
                assert len(peer.i2c)==30,len(peer.i2c)
                assert all(f'FRQ {speed} MHz'.encode() in x for x in peer.rx if x.startswith(b'SPI '))
                assert peer.matrix==working_matrix().matrix.words
                assert dial.call_count==2
                print('PASS socketpair SCLK/FCLK',speed,speed*5,'I2C commands',len(peer.i2c),'3 FIFO / CFG / noise+signal')
        finally:
            if owner._thread and not owner.failed: owner.close()
            a.close();c.close();thread.join(3)
            assert not thread.is_alive() and not peer.err,peer.err
