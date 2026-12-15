"""No physical connections. Local socketpair replay of bounded diagnostic workflows."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from calibration_campaign.settings import Settings
from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import FCLK_BANKS, SafetyError
from kpx_v063 import experimental_noise as exp
from kpx_v063.session import FULL_FAST
from test_v72c import replay


def test_reference_and_clock_grid():
    doc,rows=exp.reference_pixels(); assert len(rows)==16
    grid=exp.clock_grid(rows); assert (grid[0],grid[-1],len(grid))==(476,544,69)
    assert all(set(range(p['center_code']-20,p['center_code']+21))<=set(grid) for p in rows)
    assert len(FCLK_BANKS[50])==60
    for s,f in exp.CLOCK_PAIRS:
        o=exp.clock_options(s,f);assert o.hold_fclk and o.clocks.exposure==o.clocks.configure==o.clocks.readout==f
        assert o.clocks.sclk.fifo==s
    with pytest.raises(ValueError):exp.clock_options(20,25)


def test_fit_with_saturation_and_individual_window():
    x=np.arange(476,545); y=np.rint(5000*np.exp(-.5*((x-510)/3)**2)).astype(int)
    n=np.stack((y,y),axis=1)[:,:,None];s=np.zeros_like(n,bool)
    r=exp.features(x,n,s,((1,18),),np.arange(1024)*.9,5000,{(1,18):510})[0]
    assert r['points']==41 and r['strict_complete'] and abs(r['center_code']-510)<.1 and abs(r['sigma_code']-3)<.2
    s[34,0,0]=True
    r=exp.features(x,n,s,((1,18),),np.arange(1024)*.9,5000,{(1,18):510})[0]
    assert r['saturated_samples']==1 and not r['strict_complete']


def test_clock_workflow_socketpair(tmp_path):
    # Full phases/pairs but tiny grid. Full original reference remains in manifest.
    settings=replace(Settings(),enable_pipeline=False,enable_live_gui=False,generate_plots=False)
    with replay(tmp_path) as (owner,peer,dial),patch.object(exp,'clock_grid',return_value=(503,504)),patch.object(exp,'REPEATS',1):
        report,folder=exp.run_clock_noise(owner,settings,Controls(0,16,5000))
        assert report['state']=='complete' and report['restored'] and report['confirmed_frames']==10
        for s,f in exp.CLOCK_PAIRS:
            assert any(line.startswith(b'SPI READ CMD 85 ') and line.endswith(f'FRQ {s} MHz\r\n'.encode()) for line in peer.rx)
            assert all(p in peer.i2c for p in (FCLK_BANKS[f][i:i+2] for i in range(0,60,2)))
        # No CFG at trial SCLK; ordinary apply retains its existing gate.
        assert all(b'FRQ 5 MHz' in line or b'FRQ 1 MHz' in line for line in peer.rx if line.startswith(b'SPI WRITE CMD 120 '))
        owner.close();assert peer.matrix==owner.working.matrix.words and bytes(peer.kipix)==peer.original_kipix


def test_dl_workflow_socketpair(tmp_path):
    settings=replace(Settings(),enable_pipeline=False,enable_live_gui=False,generate_plots=False)
    with replay(tmp_path) as (owner,peer,dial),patch.object(exp,'DL_GRID',(503,504)),patch.object(exp,'SIGNAL_GRID',(540,)),patch.object(exp,'REPEATS',1):
        report,folder=exp.run_dl_exposure(owner,settings,Controls())
        assert report['state']=='complete' and report['restored'] and report['confirmed_frames']==16
        assert {10000000,5000000,2000000}<={int(x.split()[-1]) for x in peer.rx if x.startswith(b'SET_PINS SHUTTER 0 TIME ')}
        assert sum(x[0] for x in peer.shots)==2
        owner.close();assert peer.dcr==bytes.fromhex('10171e103300ae022802d7016601')
        assert peer.matrix==owner.working.matrix.words and bytes(peer.kipix)==peer.original_kipix


def test_normal_apply_rejects_experimental_rates(tmp_path):
    with replay(tmp_path) as (owner,peer,dial):
        with pytest.raises(SafetyError):owner.apply(Controls(),exp.clock_options(20,100))
        with pytest.raises(SafetyError):owner.apply(Controls(),exp.clock_options(10,50))
