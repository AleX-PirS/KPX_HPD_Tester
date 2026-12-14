"""Run the r04 campaign duration model without opening a socket."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mgpd_direct.duration_model import Workload
from mgpd_direct.protocol import SpiClocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload', type=Path, help='JSON fields for Workload')
    p.add_argument('--sclk', type=int, nargs=3, default=(1,1,1), metavar=('REG','CFG','FIFO'))
    args = p.parse_args()
    workload = Workload() if args.workload is None else Workload(**json.loads(args.workload.read_text(encoding='utf-8')))
    print(json.dumps(workload.estimate(SpiClocks(*args.sclk)), indent=2))


if __name__ == '__main__':
    main()
