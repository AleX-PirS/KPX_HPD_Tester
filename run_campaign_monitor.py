"""Read-only graphical monitor for a KPX calibration campaign."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,help="Каталог кампании")
    parser.add_argument("--results-dir",type=Path,help="Корень результатов")
    parser.add_argument("--screenshot",type=Path,help="Сохранить PNG после загрузки и закрыть монитор")
    parser.add_argument("--layer",help="Начальный слой карты, например count или threshold")
    parser.add_argument("--signal",action="store_true",help="Открыть доступную S-кривую выбранной карты")
    parser.add_argument("--amplitude",type=int,choices=(80,40,20),help="Амплитуда отображаемой S-кривой, мВ")
    parser.add_argument("--voltage-axis",action="store_true",help="Ось подробного графика в мВ")
    args = parser.parse_args()
    # Restrict native compute threads inside this process before importing NumPy.
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    from dataclasses import replace
    from calibration_campaign.settings import Settings, result_root
    settings=Settings.from_user()
    if args.results_dir is not None:
        settings=replace(settings,results_dir=str(args.results_dir))
    if settings.gui_low_priority:
        import psutil
        try:
            process=psutil.Process()
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 10)
        except (OSError,psutil.Error):
            pass
    from PyQt6.QtWidgets import QApplication
    from calibration_campaign.monitor_gui import Monitor
    app=QApplication([sys.argv[0]])
    campaign=args.campaign.resolve() if args.campaign else None
    from calibration_campaign.storage import read_json
    if campaign is not None and str(read_json(campaign/"metadata"/"campaign.json",{}).get("schema","")).startswith("kpx-csa-"):
        from calibration_campaign.csa_monitor import CsaMonitor
        window=CsaMonitor(campaign,args.screenshot)
        window.show()
        return app.exec()
    window=Monitor(result_root(settings),campaign,settings,args.screenshot)
    if args.screenshot and args.signal:
        window.resize(1450,980)
    if args.layer:
        index=window.layers.findData(args.layer)
        if index<0:
            parser.error("Неизвестный слой карты")
        window.layers.setCurrentIndex(index)
    if args.signal:
        window.signal.setChecked(True)
    if args.amplitude:
        window.amplitude.setCurrentIndex(window.amplitude.findData(args.amplitude))
    if args.voltage_axis:
        window.mv.setChecked(True)
    window.show()
    return app.exec()


if __name__=="__main__":
    raise SystemExit(main())
