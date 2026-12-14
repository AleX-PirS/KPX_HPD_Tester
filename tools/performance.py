"""Recalculate FAST v01 aggregates and transparent throughput scenarios."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODES = {
    'fast_v01_scope_measured_shot_count': 71_856,
    'fast_audit_simulated_plan': 79_965,
    'full_single_strict_no_pilot': 393_216,
    'full_all_strict_no_pilot': 1_179_648,
    'statistical_audit_plan': 447_648,
    'neural_audit_plan': 490_848,
    'verification_audit_plan': 14_844,
    'scurves_audit_plan': 140_484,
    'semifull_audit_plan': 704_285,
    'allinclusive_audit_plan': 4_037_373,
}


def estimate_ms(*, p_upload, waits_ms, residual_ms):
    if not 0 <= p_upload <= 1 or min(waits_ms,residual_ms) < 0:
        raise ValueError('invalid scenario')
    cfg_ms = 8 * (3 + 4096 + 4) / 1e3  # SCLK=1 MHz, includes original v2.05 tail
    read_ms = 8 * 3 * (3 + 2048) / 1e3
    return 10 + read_ms + p_upload * cfg_ms + waits_ms + residual_ms


def scenarios():
    for name,p,ms in [('compat_full',1,550),('fast_keep_delays',.02,550),
                      ('poll_full_upload',1,0),('fast_mix_25pct',.25,0),
                      ('fast_mix_2pct',.02,0),('fast_unchanged',0,0)]:
        for r in (0,30,80,150):
            cycle = estimate_ms(p_upload=p,waits_ms=ms,residual_ms=r)
            yield dict(scenario=name,upload_per_shot=p,programmed_wait_ms=ms,unknown_residual_ms=r,
                       cycle_ms=round(cycle,6),**{mode:round(n*cycle/3.6e6,6) for mode,n in MODES.items()})


def aggregate(data):
    groups = defaultdict(list)
    for row in data:
        if row['source'] == 'hardware':
            groups[row['stage']].append(row)
    output = []
    columns = ('successful_exposures','native_attempts_known','failed_unknown','wall_s','pixel_reads',
               'accepted_readouts','threshold_writes','trim_map_commits','mode_initializations')
    groups['total'] = [row for rows in groups.values() for row in rows]
    for stage, rows in groups.items():
        total = {c:sum(float(row[c]) for row in rows) for c in columns}
        span = [float(r['wall_s']) / int(r['successful_exposures']) for r in rows]
        total.update(stage=stage, n_rows=len(rows), wall_h=total['wall_s']/3600,
                     mean_s=total['wall_s']/total['successful_exposures'],
                     mean_pixels=total['pixel_reads']/total['successful_exposures'],
                     min_row_mean_s=min(span),max_row_mean_s=max(span))
        output.append(total)
    return output


def pooled_ols(data):
    pairs = [(int(r['pixel_reads'])/int(r['successful_exposures']),
              float(r['wall_s'])/int(r['successful_exposures']))
             for r in data if r['source']=='hardware']
    xbar = sum(x for x,_ in pairs)/len(pairs)
    ybar = sum(y for _,y in pairs)/len(pairs)
    b = sum((x-xbar)*(y-ybar) for x,y in pairs) / sum((x-xbar)**2 for x,_ in pairs)
    a = ybar - b*xbar
    r2 = 1 - sum((y-a-b*x)**2 for x,y in pairs)/sum((y-ybar)**2 for _,y in pairs)
    return {'intercept_s':a,'slope_s_per_pixel':b,'r_squared':r2,'groups':len(pairs)}


def _csv(output, records):
    rows = list(records)
    with output.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    inp = ROOT/'fixtures'/'performance'
    with (inp/'fast_v01_operation_totals.csv').open(encoding='utf-8',newline='') as stream:
        data = list(csv.DictReader(stream))
    scope = json.loads((inp/'fast_v01_scope.json').read_text(encoding='utf-8'))
    interval = (datetime.fromisoformat(scope['selection_complete_utc']) -
                datetime.fromisoformat(scope['created_utc'])).total_seconds()
    actual = aggregate(data)
    _csv(args.output/'fast_v01_aggregates.csv',actual)
    _csv(args.output/'frame_campaign_scenarios.csv',scenarios())
    information = dict(campaign_seconds=interval,campaign_hours=interval/3600,
                       unattributed_seconds=interval-actual[-1]['wall_s'],pooled_ols=pooled_ols(data))
    (args.output/'fast_v01_timing.json').write_text(json.dumps(information,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(information,indent=2))


if __name__ == '__main__':
    main()
