"""Launch the operator panel. Simulation is the startup default."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench",type=Path)
    parser.add_argument("--backend",choices=("LEGACY","DIRECT_COMPAT","DIRECT_FAST","SIMULATION"),
                        default="SIMULATION")
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--screenshot",type=Path,help="Снимок рабочего окна в автономном режиме")
    args = parser.parse_args()
    if args.screenshot and args.backend != "SIMULATION":
        parser.error("--screenshot доступен только в режиме симуляции")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key,"1")

    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    from calibration_campaign.direct_setup import DirectSetup
    from calibration_campaign.hardware_gui import HardwareWindow

    app = QApplication([sys.argv[0]])
    window = HardwareWindow(work=args.bench,backend=args.backend,
                            setup=DirectSetup.load(args.profile) if args.profile else None)
    window.show()
    if args.screenshot:
        def screenshot():
            result = window.grab().save(str(args.screenshot))
            window.close()
            app.exit(0 if result else 1)
        window.connect_stand()
        window.apply()
        QTimer.singleShot(400,screenshot)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
