#!/usr/bin/env python3
"""Matched mini-proxy capacity comparison: archived P-IB versus GB200.

Only T={1,2,4,8}, R=32, B={1,16}, 8-byte pointer writes, 16x256
producers, 1000 measured/100 warmup iterations. Reads evidence; runs no jobs.
All paths default relative to this repository, independent of the shell cwd.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / 'results/sec43/20260911T100041Z'
SUMMARY = REPO / 'results/gb200/20260913-capacity-summary'
SHAPES = {(t, b) for t in (1, 2, 4, 8) for b in (1, 16)}
USEFUL = 16 * 256 * 1000
TOTAL_WRITES = 16 * 256 * (100 + 1000 + 2)
PLATFORMS = {'pib': 'H200 + Xeon, 200 Gb/s IB', 'gb200': 'GB200 + Grace, 400 Gb/s IB'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Sources:
    def __init__(self):
        self.files = {}

    def read(self, path):
        path = Path(path).resolve()
        data = path.read_bytes()
        try:
            label = str(path.relative_to(REPO))
        except ValueError:
            label = str(path)
        self.files[label] = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        return data.decode('utf-8')

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.read(path))))

    def json(self, path):
        return json.loads(self.read(path))


def opts(args):
    result = {}; i = 0
    while i < len(args):
        item = str(args[i])
        if item.startswith('--'):
            if '=' in item:
                key, val = item.split('=', 1); result[key] = val
            elif i + 1 < len(args) and not str(args[i + 1]).startswith('--'):
                result[item] = str(args[i + 1]); i += 1
            else:
                result[item] = True
        i += 1
    return result


def check_command(args, workers, batch):
    option = opts(args)
    exact = {'--mode': 'msgrate', '--bytes': '8', '--buf': 'gpu', '--cpu-base': '8',
             '--threads': str(workers), '--rings': '32', '--chain': str(batch),
             '--ctas': '16', '--cta-threads': '256', '--iters': '1000', '--warmup': '100'}
    defaults = {'--push': 'fenced', '--inline': 'off', '--consumed-cache': 'off',
                '--producer': 'atomic', '--compl': 'host', '--worker': 'normal',
                '--ring-loc': 'pinned', '--ack-loc': 'pinned', '--send-inline': 'off', '--sig-every': '64'}
    for key, value in exact.items():
        require(option.get(key) == value, f'command mismatch {key}: {option.get(key)} != {value}')
    for key, value in defaults.items():
        require(option.get(key, value) == value, f'nonmatching protocol {key}={option.get(key)}')
    require('--local' not in option and '--allow-oversub' not in option, 'local/oversubscribed capacity is outside this comparison')
    return option


def check_output(row, workers, batch):
    exact = dict(bytes=8, ctas=16, threads=256, iters=1000, msgs=USEFUL,
                 producers_per_queue=128, queues=32, queue_slots=1024)
    for key, expected in exact.items():
        require(int(row[key]) == expected, f'output mismatch {key}: {row[key]} != {expected}')
    require(row['mode'] == 'mproxy_msgrate', 'wrong output mode')
    require(row['transport'] == f'mproxy_T{workers}_R32_B{batch}', 'unexpected protocol suffix or transport')
    rate, elapsed = float(row['mmps']), float(row['ms'])
    require(math.isfinite(rate) and math.isfinite(elapsed) and min(rate, elapsed) > 0, 'invalid rate/event time')
    # Both event milliseconds and Mmsg/s print four decimals; allow that
    # rounding, not an arbitrary relative error in message accounting.
    tolerance = .000051 + rate * .000051 / elapsed
    require(abs(rate - USEFUL / (elapsed * 1000)) <= tolerance, 'rate inconsistent with useful messages/event time')
    return rate, elapsed


def check_log(text, workers):
    fields = lambda line: dict(re.findall(r'([\w-]+)=([^\s,]+)', line))
    validations = [fields(line) for line in text.splitlines() if '[mproxy] VALIDATE ' in line]
    require(len(validations) == 1 and all(validations[0].get(k) == v for k, v in
        dict(mode='msgrate', pe='1', inline='0', checked='32768', mismatched='0').items()), 'payload validation does not match the selected pointer workload')
    protocol = [fields(line) for line in text.splitlines() if '[mproxy] OPTS ' in line]
    require(len(protocol) == 1, 'expected one protocol record')
    for key, value in {'push': 'fenced', 'inline': 'off', 'consumed-cache': 'off',
                       'producer': 'atomic', 'compl': 'host', 'worker': 'normal'}.items():
        require(protocol[0].get(key) == value, f'logged protocol mismatch: {key}')
    affinity = [fields(line) for line in text.splitlines() if '[mproxy] AFFINITY ' in line]
    actual = {(int(r['pe']), int(r['t']), int(r['cpu']), int(r['numa']), int(r['ok'])) for r in affinity}
    expected = {(pe, t, 8 + t, 0, 1) for pe in (0, 1) for t in range(workers)}
    require(actual == expected and len(affinity) == 2 * workers, 'worker affinity evidence differs from the matched policy')


def read_pib(archive, sources):
    outputs = sources.csv(archive / 'e2.csv')
    cells = {r['cell']: r for r in sources.csv(archive / 'cells.csv')}
    wire = sources.csv(archive / 'wire.csv')
    runs = []
    for row in outputs:
        match = re.fullmatch(r'T([1248])_R32_B(1|16)', row.get('cfg', ''))
        if not (match and row.get('stack') == 'mproxy' and row.get('leg') == 'r4'
                and row.get('mode') == 'mproxy_msgrate' and row.get('bytes') == '8'):
            continue
        workers, batch = map(int, match.groups())
        meta = cells[row['cell']]
        require(meta['valid'] == '1' and meta['rc'] == '0' and meta['rows'] == '1', 'archived cell failed validity gate')
        if meta['flags'].strip():
            # run_sec43.sh accumulates flags outside its retry loop. An empty
            # launcher-only first attempt can leave RC137 on a successful cell.
            require(meta['attempts'] == '2' and all(re.fullmatch(r'RC\d+|TIMEOUT', flag)
                    for flag in meta['flags'].split()), 'unexplained historical archive flag')
            prior = sources.read(archive / 'cellerr' / f'c{row["cell"]}_a1.err')
            require(all(line.startswith(('srun', 'slurmstepd')) for line in prior.splitlines() if line.strip()),
                    'failed first attempt contained benchmark output; cannot treat as empty launch retry')
        require(meta['rep'] == row['rep'] and meta['leg'] == 'r4' and meta['cfg'] == row['cfg'], 'archive metadata join mismatch')
        check_command(shlex.split(meta['cmd']), workers, batch)
        rate, elapsed = check_output(row, workers, batch)
        stderr = archive / 'cellerr' / f'c{row["cell"]}_a{meta["attempts"]}.err'
        check_log(sources.read(stderr), workers)
        counters = [r for r in wire if r['cell'] == row['cell']]
        hosts = {r['host'] for r in counters}
        require(len(hosts) == 2 and row['host'] in hosts, 'physical counter endpoints missing')
        sender = row['host']; receiver = next(iter(hosts - {sender}))
        def delta(host, key):
            records = {r['when']: r for r in counters if r['host'] == host}
            require(set(records) == {'pre', 'post'}, 'counter endpoints incomplete')
            return int(records['post'][key]) - int(records['pre'][key])
        tx, rx = delta(sender, 'xmit_pkts'), delta(receiver, 'rcv_pkts')
        require(min(tx, rx) >= TOTAL_WRITES, 'P-IB physical packets below useful+drain writes')
        runs.append(dict(platform='pib', workers=workers, batch=batch, rep=int(row['rep']),
                         Mmsg_s=rate, event_ms=elapsed, source_cell=row['cell'],
                         source_path=str(archive / 'e2.csv'), command=meta['cmd'].strip(),
                         log_path=str(stderr), sender=sender, receiver=receiver,
                         sender_tx_packets=tx, receiver_rx_packets=rx,
                         source_group='', binary_sha256='', attempts=int(meta['attempts']),
                         historical_flags=meta['flags']))
    check_matrix(runs, 'P-IB')
    return runs


def stored_path(value):
    path = Path(value)
    # Summaries preserve absolute paths. Re-anchor their results/ suffix when
    # reviewing an otherwise intact clone on another workstation.
    if 'results' in path.parts:
        candidate = REPO.joinpath(*path.parts[path.parts.index('results'):])
        if candidate.exists(): return candidate
    return path if path.is_absolute() else REPO / path


def read_gb200(summary, sources):
    path = summary / 'groups.json'
    groups = sources.json(path) if path.exists() else sources.csv(summary / 'groups.csv')
    runs = []
    selected = []
    for group in groups:
        match = re.fullmatch(r'capacity-proxy-T([1248])R32B(1|16)', group.get('cell', ''))
        if not match: continue
        workers, batch = map(int, match.groups())
        require(group['family'] == 'mproxy' and group['mode'] == 'msgrate', 'wrong GB200 group family/mode')
        require(int(group['n_valid']) == 3 and int(group['expected_repeats']) == 3
                and group['repetition_status'] == 'complete' and int(group['n_invalid']) == 0
                and int(group['n_incomplete']) == 0, 'GB200 comparison requires three complete valid runs')
        paths = group['result_paths'] if isinstance(group['result_paths'], list) else json.loads(group['result_paths'])
        require(len(paths) == 3, 'GB200 per-run provenance missing')
        values = []
        for value in paths:
            result_path = stored_path(value)
            result = sources.json(result_path)
            command_path = result_path.with_name('command.json')
            command = sources.json(command_path)
            require(result['valid'] is True and result['exit_code'] == 0 and not result.get('errors')
                    and not result.get('extra_flags'), 'GB200 run failed validity gate')
            binary_index = next(i for i, arg in enumerate(command['command']) if Path(arg).name == command['cell']['binary'])
            check_command(command['command'][binary_index + 1:], workers, batch)
            require(len(result['rows']) == 1, 'GB200 aggregate output missing/duplicated')
            rate, elapsed = check_output(result['rows'][0], workers, batch)
            log_path = result_path.with_name('raw.log')
            raw = sources.read(log_path); check_log(raw, workers)
            identities = [json.loads(m) for m in re.findall(r'\[gb200-rank\]\s+(\{[^\n]+\})', raw)]
            require(len(identities) == 2 and len({str(i['rank']) for i in identities}) == 2, 'GB200 binary identities missing')
            require(len({i['sha256'] for i in identities}) == 1, 'GB200 endpoint binaries differ')
            tx = result['wire']['local']['port_xmit_packets']; rx = result['wire']['peer']['port_rcv_packets']
            require(min(tx, rx) >= TOTAL_WRITES, 'GB200 physical packets below useful+drain writes')
            runs.append(dict(platform='gb200', workers=workers, batch=batch, rep=int(command['rep']),
                             Mmsg_s=rate, event_ms=elapsed, source_cell=command['cell']['name'],
                             source_path=str(result_path), command=json.dumps(command['command']),
                             log_path=str(log_path), sender=result['rows'][0]['host'],
                             receiver=next(i['host'] for i in identities if str(i['rank']) == '1'),
                             sender_tx_packets=tx, receiver_rx_packets=rx,
                             source_group=group['group_id'], binary_sha256=identities[0]['sha256'],
                             attempts=1, historical_flags=''))
            values.append(rate)
        for suffix, fn in (('median', statistics.median), ('min', min), ('max', max)):
            require(abs(float(group['completed_rate_mmsg_s_' + suffix]) - fn(values)) < 1e-7,
                    'GB200 summary differs from its per-run sources')
        selected.append(group['group_id'])
    check_matrix(runs, 'GB200')
    require(len(selected) == 8, 'GB200 summary must contain exactly eight matching groups')
    return runs, selected


def check_matrix(runs, platform):
    groups = defaultdict(list)
    for run in runs: groups[run['workers'], run['batch']].append(run['rep'])
    require(set(groups) == SHAPES, f'{platform}: missing/extra worker-batch shape')
    require(all(sorted(reps) == [1, 2, 3] for reps in groups.values()), f'{platform}: require one run per repetition1,2,3')


def comparison(runs):
    rows = []
    for workers, batch in sorted(SHAPES):
        row = dict(workers=workers, rings=32, batch=batch, bytes=8, ctas=16,
                   producer_threads=256, iters=1000, warmup=100, repeats_per_platform=3)
        for platform in PLATFORMS:
            selected = sorted([r for r in runs if (r['platform'], r['workers'], r['batch']) ==
                               (platform, workers, batch)], key=lambda r: r['rep'])
            values = [r['Mmsg_s'] for r in selected]
            for suffix, fn in (('median', statistics.median), ('min', min), ('max', max)):
                row[platform + '_Mmsg_s_' + suffix] = fn(values)
            row[platform + '_run_rates'] = json.dumps(values)
            row[platform + '_sources'] = json.dumps([dict(cell=r['source_cell'], path=r['source_path'],
                                                        group_id=r['source_group'], rep=r['rep']) for r in selected])
        row['gb200_over_pib_median'] = row['gb200_Mmsg_s_median'] / row['pib_Mmsg_s_median']
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def plot(rows, output):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/gb200-compare-capacity-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.bbox': 'tight'})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    for ax, batch in zip(axes, (1, 16)):
        selected = [r for r in rows if r['batch'] == batch]
        x = [r['workers'] for r in selected]
        for platform, color, marker in (('pib', '#3b668e', 's'), ('gb200', '#bd6e27', 'o')):
            y = [r[platform + '_Mmsg_s_median'] for r in selected]
            lo = [v - r[platform + '_Mmsg_s_min'] for v, r in zip(y, selected)]
            hi = [r[platform + '_Mmsg_s_max'] - v for v, r in zip(y, selected)]
            ax.errorbar(x, y, yerr=[lo, hi], color=color, marker=marker,
                        capsize=4, linewidth=1.8, label=PLATFORMS[platform])
        ax.set_xticks((1, 2, 4, 8)); ax.set_xlabel('CPU workers (one QP each)')
        ax.set_ylabel('Completed useful message rate (Mmsg/s)')
        ax.set_title(f'Batch limit B={batch}'); ax.set_ylim(bottom=0); ax.grid(alpha=.2)
    fig.suptitle('H200 + Xeon / 200 Gb/s IB vs GB200 + Grace / 400 Gb/s IB', fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, -.065), ncol=2, frameon=False)
    fig.text(.5, -.105, 'R=32; 16×256 GPU producers; 8 B pointer writes. Median and full range of three runs.', ha='center', fontsize=8)
    fig.text(.5, -.16, 'Platform comparison; these measurements do not isolate coherence. The low GB200 T4/B16 repeat is retained.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, .93))
    for extension in ('pdf', 'png'):
        fig.savefig(output / ('capacity_platform_comparison.' + extension), dpi=220)
    plt.close(fig)


def export(archive, summary, output, make_plot=True):
    archive, summary, output = (Path(p).resolve() for p in (archive, summary, output))
    sources = Sources()
    pib = read_pib(archive, sources)
    gb200, selected = read_gb200(summary, sources)
    runs = sorted(pib + gb200, key=lambda r: (r['platform'], r['batch'], r['workers'], r['rep']))
    rows = comparison(runs)
    # Retain the topology/build context supporting the platform captions. These
    # are contextual evidence, not substituted numerical data for either curve.
    for path in (archive / 'topo_kolyoz59.txt', archive / 'topo_kolyoz58.txt',
                 archive / 'versions.txt', archive / 'README.md',
                 REPO / 'results/gb200/20260913-initial/inventory-local.txt',
                 REPO / 'results/gb200/20260913-initial/stack-inventory.md',
                 REPO / 'results/gb200/20260913-build-final/mproxy_bench.command',
                 REPO / 'scripts/proxies/run_sec43.sh', Path(__file__)):
        sources.read(path)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'comparison.csv', rows); write_csv(output / 'runs.csv', runs)
    if make_plot:
        plot(rows, output)
    else:
        for extension in ('pdf', 'png'):
            (output / ('capacity_platform_comparison.' + extension)).unlink(missing_ok=True)
    manifest = dict(platforms=PLATFORMS, archive=str(archive), summary=str(summary),
                    source_files=dict(sorted(sources.files.items())), gb200_group_ids=selected,
                    pib_cells=[r['source_cell'] for r in pib], useful_messages=USEFUL,
                    expected_warmup_plus_measurement_writes=TOTAL_WRITES,
                    selection='R4 mini-proxy only, T1/2/4/8, R32, B1/16, 8B pointer writes,16x256 producers,1000/100 iterations, reps1/2/3',
                    aggregation='median/min/max of all three independent process runs; no exclusions or pooled samples',
                    causal_scope='platform comparison, not an isolated coherence intervention')
    (output / 'source-manifest.json').write_text(json.dumps(manifest, indent=2))
    low = next(r for r in rows if (r['workers'], r['batch']) == (4, 16))
    lines = ['# Matched mini-proxy capacity: P-IB and GB200', '',
             'H200 + Xeon / 200 Gb/s InfiniBand versus GB200 + Grace / 400 Gb/s InfiniBand. '
             'This is a platform comparison; it does not isolate cache coherence as the cause of a difference.', '',
             '[Comparison CSV](comparison.csv) contains exactly eight matched worker/batch points; '
             '[all 48 process runs](runs.csv) preserve rates, event times, commands, selected cells, logs and physical packet counts. '
             '[Source manifest](source-manifest.json) records every read source file and its SHA256.', '',
             '## Matched controls', '',
             '- Workers T=1,2,4,8; 32 rings; batch limits B=1,16; one NIC QP per worker.',
             '- 16 CTAs × 256 GPU threads, 128 producers/ring, 1,024 slots/ring.',
             '- 8-byte GPU source payloads, pointer descriptors, fenced publication, atomic reservation, consumed-cache off.',
             '- Mapped pinned-host rings and completion counters; normal verbs workers; no inline payload, FIFO-only worker, GDR completion, or managed-memory treatment.',
             '- 1,000 measured and 100 warmup iterations per producer; worker CPU base8 and observed CPUs8–15 on NUMA0 as applicable.',
             '- CUDA-event timing includes one final signaled drain write per producer. Numerator is4,096,000 useful writes; warmup+measurement emits4,513,792 writes including drains.', '',
             'P-IB data are selected from e2.csv by leg r4, stack mproxy, mode mproxy_msgrate, bytes8 and the exact T/R/B configuration, '
             'then joined to cells.csv and successful-attempt stderr. The exporter verifies command/protocol/geometry, payload validation, '
             'worker placement and packet lower bounds. GB200 groups require three complete valid runs; their raw results, commands, '
             'logs, binary hashes, physical packets and summary min/median/max are checked again.', '',
             'P-IB cell977 (T2/B16, repeat3) retains historical RC137 from an empty first launch. The exporter verifies that attempt1 '
             'contains only Slurm launcher chatter, then validates successful attempt2 (final rc0). Both attempt provenance and the historical '
             'flag are retained; the benchmark measurement itself is included.', '',
             '## Spread and interpretation limits', '',
             'Error bars span every recorded run. The GB200 T4/B16 rates are ' +
             ', '.join(f'{v:.4f}' for v in json.loads(low['gb200_run_rates'])) + ' Mmsg/s; the low repeat remains included.', '',
             'The platforms differ in GPU/CPU architecture and clocks, NIC topology/link rate/firmware, driver, host compiler and RDMA provider. '
             'Main-process affinity differs (P-IB0–127 versus GB2000–31), as do launchers. CPU timestamp-counter frequency is not CPU core frequency. '
             'The historical pub1 binary is identified, but its complete dirty source snapshot and exact build command are not preserved; matching '
             'workload/protocol controls do not imply byte-identical builds.', '',
             'Increasing worker count also increases QP count. These finite runs do not establish a universal throughput ceiling or long-duration stability. '
             'Final fixed-pattern payload checks do not uniquely identify each repeated write; whole-process packet counts include setup and warmup. '
             'Neither a faster link nor coherence alone is identified as the explanation by these two curves.', '',
             'Each batch panel has its own linear y-axis range; compare values using the tick labels. No run is dropped or averaged across platforms.', '']
    if make_plot:
        lines += ['![Matched capacity](capacity_platform_comparison.png)', '', '[PDF figure](capacity_platform_comparison.pdf)', '']
    (output / 'README.md').write_text('\n'.join(lines))
    return dict(output=str(output), matched_points=len(rows), runs=len(runs), source_files=len(sources.files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pib', type=Path, default=ARCHIVE)
    parser.add_argument('--summary', type=Path, default=SUMMARY)
    parser.add_argument('--out', type=Path, default=REPO / 'results/gb200/capacity-platform-comparison')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    print(json.dumps(export(args.pib, args.summary, args.out, not args.no_plot), indent=2))
