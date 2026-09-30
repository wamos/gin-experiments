#!/usr/bin/env python3
"""Export tables and figures from GB200 summarize.py output.

Reads groups.json (or groups.csv) and cells.csv; runs no benchmarks. Default
figures require complete, valid, independent three-run groups. Rerun with the
same summary inputs after later campaigns finish; outputs never pool raw
samples, configurations or campaigns. Matplotlib is needed for plots.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def unpack(value, default):
    if isinstance(value, type(default)):
        return value
    try:
        result = json.loads(value)
        return result if isinstance(result, type(default)) else default
    except (ValueError, TypeError):
        return default


def arguments(group):
    signature = unpack(group.get('configuration_json'), {})
    args = signature.get('args', signature.get('cell', {}).get('args', []))
    result = {}
    i = 0
    while i < len(args):
        arg = str(args[i])
        if arg.startswith('--'):
            if '=' in arg:
                key, val = arg.split('=', 1)
                result[key] = val
            elif i + 1 < len(args) and not str(args[i + 1]).startswith('--'):
                result[arg] = str(args[i + 1])
                i += 1
            else:
                result[arg] = True
        i += 1
    return result


def environment(group):
    return unpack(group.get('configuration_json'), {}).get('environment', {})


def discipline(group):
    return arguments(group).get('--disc', '0') if group.get('family') == 'gin' else ''


def backend(group):
    family = group.get('family', '')
    if family == 'gin':
        return 'GDAKI' if str(environment(group).get('NCCL_GIN_TYPE')) == '3' else 'GIN Proxy'
    if family == 'ibgda':
        return 'NVSHMEM IBRC' if str(environment(group).get('NVSHMEM_IB_ENABLE_IBGDA')) == '0' else 'NVSHMEM IBGDA'
    return {'mgda': 'mini-gda', 'mproxy': 'mini-proxy', 'ucclep': 'UCCL-EP'}.get(family, family)


def scope_label(value):
    return {'completed_background_in_probe_window': 'background completions',
            'completed_shared_ring_in_probe_window_including_probes': 'background + probe completions',
            'completed_work_over_timed_kernel': 'finite completed work',
            'completed_work_including_all_channel_quiet': 'finite work + all-channel QUIET'}.get(value, value)


def eligible(group, include_partial=False):
    count = number(group.get('n_valid'))
    if not count or count < 1:
        return False, 'no valid runs'
    if include_partial:
        return True, ''
    if count != 3 or number(group.get('expected_repeats')) != 3:
        return False, 'requires exactly three planned valid runs'
    if group.get('repetition_status') != 'complete':
        return False, 'repetitions incomplete'
    if number(group.get('n_invalid', 0)) != 0 or number(group.get('n_incomplete', 0)) != 0:
        return False, 'group has invalid or incomplete runs'
    reps = unpack(group.get('reps'), [])
    if len(reps) != 3 or len(set(map(str, reps))) != 3:
        return False, 'independent repetition identities missing'
    return True, ''


def read_groups(summaries, include_partial=False):
    groups, skipped, inputs, notes = [], [], [], []
    seen = {}
    for summary in summaries:
        summary = Path(summary).resolve()
        source = summary / 'groups.json'
        if source.exists():
            rows = json.loads(source.read_text())
        else:
            source = summary / 'groups.csv'
            with source.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
        inputs.append({'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
        cells_path = summary / 'cells.csv'
        if cells_path.exists():
            with cells_path.open(newline='') as stream:
                states = Counter(r.get('status', 'unknown') for r in csv.DictReader(stream))
            if states.get('invalid') or states.get('incomplete'):
                notes.append(f'{summary.name}: source cells include {states.get("invalid", 0)} invalid and '
                             f'{states.get("incomplete", 0)} incomplete cells; none enters figures.')
        for original in rows:
            group = dict(original)
            gid = group.get('group_id')
            if not gid:
                raise ValueError(f'{source}: group_id missing')
            identity = str(gid)
            # The same immutable group can appear in a combined summary and
            # an individual campaign summary. Conflicting snapshots are unsafe.
            canonical = json.dumps(group, sort_keys=True, default=str)
            if identity in seen:
                if seen[identity] != canonical:
                    raise ValueError(f'conflicting snapshots for group {gid}; use one fresh combined summary')
                continue
            seen[identity] = canonical
            group['_summary_source'] = str(source)
            ok, reason = eligible(group, include_partial)
            if ok:
                groups.append(group)
            else:
                skipped.append(dict(group_id=gid, campaign=group.get('campaign'),
                                    cell=group.get('cell'), reason=reason))
    if skipped:
        notes.append(f'{len(skipped)} groups excluded by repetition/validity policy; see skipped_groups.csv.')
    return groups, skipped, inputs, notes


def metric(group, key, suffix='median', scale=1):
    value = number(group.get(key + '_' + suffix))
    return value / scale if value is not None else None


def metric_complete(group, key):
    return (number(group.get(key + '_n')) == number(group.get('n_valid'))
            and number(group.get('n_valid')) is not None
            and all(metric(group, key, suffix) is not None for suffix in ('median', 'min', 'max')))


def evidence(groups):
    return dict(group_ids=json.dumps([g['group_id'] for g in groups]),
                result_paths=json.dumps([p for g in groups for p in unpack(g.get('result_paths'), [])]),
                summary_sources=json.dumps(sorted({g['_summary_source'] for g in groups})))


def csv_write(path, rows, columns=None):
    columns = list(columns or [])
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def tex(value):
    if value is None or value == '':
        return '--'
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
                    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
                    '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(c, c) for c in str(value))


def fmt(value):
    value = number(value)
    return f'{value:.3f}' if value is not None else '--'


def table(output, name, rows, columns, note):
    """CSV retains provenance; LaTeX is an insertion fragment with no claims."""
    csv_write(output / (name + '.csv'), rows, [key for key, title in columns])
    lines = ['% Generated by paper_assets.py; source group IDs are in the matching CSV.',
             '% ' + note, r'\begin{tabular}{' + 'l' * len(columns) + '}', r'\hline',
             ' & '.join(tex(title) for key, title in columns) + r' \\', r'\hline']
    for row in rows:
        values = []
        for key, title in columns:
            value = row.get(key)
            values.append(tex(fmt(value) if isinstance(value, float) else value))
        lines.append(' & '.join(values) + r' \\')
    lines += [r'\hline', r'\end{tabular}', '']
    (output / (name + '.tex')).write_text('\n'.join(lines))


def oneop_path(group):
    name = group.get('cell', '')
    if name.startswith('mgda-on-'): return 'mini-gda, inline'
    if name.startswith('mgda-off-'): return 'mini-gda, pointer'
    if name.startswith('gdaki-inline-'): return 'GDAKI, inline'
    if name.startswith('gdaki-pointer-'): return 'GDAKI, pointer'
    if name.startswith('gin-proxy-pointer-'): return 'GIN Proxy, pointer'
    if name.startswith('nv-internal-') and '-scope-' not in name: return 'NVSHMEM internal'
    if name.startswith('nv-public-') and '-scope-' not in name: return 'NVSHMEM public'
    if name.startswith('nv-ibrc-'): return 'NVSHMEM IBRC'
    if name.startswith('proxy-base-'): return 'mini-proxy, baseline'
    if name.startswith('proxy-tuned-hostack-'): return 'mini-proxy, tuned host ack'
    if name.startswith('proxy-tuned-gpuack-'): return 'mini-proxy, tuned GPU ack'
    if name.startswith('ucclep-'): return f'UCCL-EP, T{group.get("workers", "?")}'
    return None


ONEOP_ORDER = ['mini-gda, inline', 'mini-gda, pointer', 'GDAKI, inline', 'GDAKI, pointer',
               'NVSHMEM internal', 'NVSHMEM public', 'NVSHMEM IBRC', 'GIN Proxy, pointer',
               'mini-proxy, baseline', 'mini-proxy, tuned host ack', 'mini-proxy, tuned GPU ack']


def select_oneop(groups, notes):
    groups = [g for g in groups if oneop_path(g) and g.get('metric') in
              {'issue', 'put_completion', 'round_trip'} and number(g.get('bytes')) == 8
              and g.get('local') not in (True, 'True', 'true')]
    defaults = [g for g in groups if 'oneop-default' in g.get('campaign', '')]
    if defaults:
        default_cells = {g['cell'] for g in defaults}
        removed = [g for g in groups if g['cell'] in default_cells and g not in defaults]
        groups = [g for g in groups if g not in removed]
        if removed:
            notes.append(f'One-op figure uses explicit oneop-default cells in preference to {len(removed)} earlier variants; all remain in all_valid_groups.csv.')
    buckets = defaultdict(dict)
    for group in groups:
        if not metric_complete(group, 'p50_ns') or not metric_complete(group, 'p99_ns'):
            notes.append(f'One-op omitted missing latency metrics: {group["group_id"]}')
            continue
        key = group['campaign'], oneop_path(group)
        mode = group['metric']
        if mode in buckets[key]:
            raise ValueError(f'multiple exact one-op variants for {key}/{mode}; select a narrower summary')
        buckets[key][mode] = group
    order = lambda item: (item[0][0], ONEOP_ORDER.index(item[0][1]) if item[0][1] in ONEOP_ORDER else 99, item[0][1])
    return sorted(buckets.items(), key=order)


def rate_record(group):
    return dict(campaign=group['campaign'], cell=group['cell'], path=backend(group),
                bytes=group.get('bytes'), workers=group.get('workers'), rings=group.get('rings'),
                chain=group.get('chain'), contexts=group.get('contexts'),
                ctas=group.get('ctas'), producer_threads=group.get('producer_threads'),
                discipline=discipline(group), iters=group.get('iters'), warmup=group.get('warmup'),
                repeats=group.get('n_valid'), rate_scope=scope_label(group.get('rate_scope', '')),
                completed_Mmsg_s=metric(group, 'completed_rate_mmsg_s'),
                completed_Mmsg_s_min=metric(group, 'completed_rate_mmsg_s', 'min'),
                completed_Mmsg_s_max=metric(group, 'completed_rate_mmsg_s', 'max'),
                goodput_GB_s=metric(group, 'goodput_GB_s'),
                goodput_GB_s_min=metric(group, 'goodput_GB_s', 'min'),
                goodput_GB_s_max=metric(group, 'goodput_GB_s', 'max'), **evidence([group]))


def prefer_paper_capacity(groups, notes):
    selected = [g for g in groups if (g.get('cell', '').startswith('capacity-') or g.get('family') == 'ucclep')
                and g.get('mode') == 'msgrate' and metric_complete(g, 'completed_rate_mmsg_s')]
    # Only substitute the explicit default-discipline rerun, with the same
    # public resource tuple. Each surviving row retains its original campaign.
    def geometry(g):
        return tuple(str(g.get(k, '')) for k in ('workers', 'contexts', 'ctas', 'producer_threads', 'bytes'))
    defaults = {geometry(g) for g in selected if backend(g) == 'GIN Proxy' and discipline(g) == '0'}
    excluded = [g for g in selected if backend(g) == 'GIN Proxy' and discipline(g) != '0' and geometry(g) in defaults]
    if excluded:
        notes.append(f'Capacity primary table prefers paper-default GIN Proxy discipline 0 over {len(excluded)} discipline variants; variants remain in all_valid_groups.csv.')
    return [g for g in selected if g not in excluded]


def trace_id(group, kind):
    """Group plotted axes only; retain campaign/build and all non-axis knobs."""
    signature = unpack(group.get('configuration_json'), {})
    opts = arguments(group)
    varying = {'--bg-ctas', '--allow-oversub'} if kind == 'load' else {
        '--bytes', '--ctas', '--contexts', '--iters', '--warmup'} if kind == 'payload' else {'--threads'}
    fixed = {key: val for key, val in opts.items() if key not in varying}
    name = group['cell']
    if kind == 'load': name = re.sub(r'-bg\d+$', '', name)
    elif kind == 'payload': name = re.sub(r'-bytes\d+$', '', name)
    elif kind == 'capacity': name = re.sub(r'-T\d+', '-T', name)
    return json.dumps(dict(campaign=group['campaign'], name=name, args=fixed,
                           env=signature.get('environment', {}),
                           binary=signature.get('binary_identities', [])), sort_keys=True)


def load_label(group):
    name = re.sub(r'^load-', '', re.sub(r'-bg\d+$', '', group['cell']))
    return name.replace('gin-proxy', 'GIN Proxy').replace('gdaki', 'GDAKI').replace('ibgda', 'IBGDA').replace('ibrc', 'IBRC').replace('proxy-', 'mini-proxy ').replace('-', ' ')


def payload_label(group):
    return {'mproxy': 'mini-proxy T4/R32/B16', 'ibgda': 'NVSHMEM IBGDA RC16'}.get(
        group.get('family'), backend(group) + (' T4' if backend(group) == 'GIN Proxy' else ''))


def plots(output, oneop, capacity, loaded, payload, notes):
    try:
        os.environ.setdefault('MPLCONFIGDIR', '/tmp/gb200-paper-matplotlib')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import ScalarFormatter
    except ImportError:
        notes.append('Matplotlib unavailable: tables exported, PDF/PNG figures not generated.')
        return []
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.bbox': 'tight'})
    files = []
    def save(fig, name):
        source_groups = ([g for key, modes in oneop for g in modes.values()] if name == 'oneop' else
                         capacity if name == 'capacity' else loaded if name == 'load' else payload)
        if any(not eligible(g)[0] for g in source_groups):
            fig.text(.5, 1.01, 'PREVIEW: includes partial repetition groups', ha='center', color='#9c2f2f', fontsize=9)
        for ext in ('pdf', 'png'):
            path = output / (name + '.' + ext)
            fig.savefig(path, dpi=220)
            files.append(path.name)
        plt.close(fig)
    if oneop:
        path_counts = Counter(key[1] for key, modes in oneop)
        labels = [key[1] + (' [' + key[0] + ']' if path_counts[key[1]] > 1 else '') for key, modes in oneop]
        fig, axes = plt.subplots(1, 3, figsize=(11.0, max(3.6, .30 * len(oneop))), sharey=True)
        for ax, mode, title, color in zip(axes, ('issue', 'put_completion', 'round_trip'),
                                         ('Issue', 'Put + completion', 'Round trip'), ('#35618f', '#3e896e', '#ad6a32')):
            for index, (key, modes) in enumerate(oneop):
                if mode not in modes: continue
                group = modes[mode]
                value = metric(group, 'p50_ns', scale=1000)
                low = value - metric(group, 'p50_ns', 'min', 1000)
                high = metric(group, 'p50_ns', 'max', 1000) - value
                ax.barh(index, value, height=.64, color=color, xerr=[[low], [high]], capsize=2)
                ax.text(value, index, ' ' + fmt(value), va='center', fontsize=7)
            ax.set_title(title); ax.set_xlabel('Latency (µs)'); ax.grid(axis='x', alpha=.2)
            ax.margins(x=.2)
        axes[0].set_yticks(range(len(labels)), labels); axes[0].invert_yaxis()
        fig.text(.5, -.015, 'Median of per-run p50; whiskers span runs. Native completion and RTT protocols differ.', ha='center', fontsize=8)
        fig.tight_layout(); save(fig, 'oneop')
    proxy = [g for g in capacity if g.get('family') == 'mproxy']
    if proxy:
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        traces = defaultdict(list)
        for g in proxy: traces[trace_id(g, 'capacity')].append(g)
        multi_campaign = len({g['campaign'] for g in proxy}) > 1
        for values in traces.values():
            values.sort(key=lambda g: number(g.get('workers')) or 0)
            x = [number(g.get('workers')) for g in values]
            y = [metric(g, 'completed_rate_mmsg_s') for g in values]
            low = [v - metric(g, 'completed_rate_mmsg_s', 'min') for g, v in zip(values, y)]
            high = [metric(g, 'completed_rate_mmsg_s', 'max') - v for g, v in zip(values, y)]
            label = 'B=' + str(values[0]['chain']) + (', ' + values[0]['campaign'] if multi_campaign else '')
            ax.errorbar(x, y, yerr=[low, high], marker='o', capsize=3, label=label)
        ax.set_xticks(sorted({int(number(g['workers'])) for g in proxy})); ax.set_xlabel('CPU workers (one QP each)')
        ax.set_ylabel('Completed message rate (Mmsg/s)'); ax.grid(alpha=.2); ax.legend(frameon=False)
        geometries = {tuple(str(g.get(k)) for k in ('rings', 'ctas', 'producer_threads')) for g in proxy}
        ax.set_title('mini-proxy: R=32, 16 CTAs × 256 producers' if geometries == {('32', '16', '256')}
                     else 'mini-proxy capacity (geometry in capacity.csv)')
        fig.tight_layout(); save(fig, 'capacity')
    if loaded:
        traces = defaultdict(list)
        for g in loaded: traces[trace_id(g, 'load')].append(g)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True)
        multi_campaign = len({g['campaign'] for g in loaded}) > 1
        for values in traces.values():
            values.sort(key=lambda g: number(g['bg_ctas']))
            x = [number(g['bg_ctas']) for g in values]
            label = load_label(values[0]) + (' [' + values[0]['campaign'] + ']' if multi_campaign else '')
            for ax, key, title in zip(axes, ('p50_ns', 'p99_ns'), ('RTT p50', 'RTT p99')):
                y = [metric(g, key, scale=1000) for g in values]
                line, = ax.plot(x, y, 'o-', markersize=4, label=label)
                ax.fill_between(x, [metric(g, key, 'min', 1000) for g in values],
                                [metric(g, key, 'max', 1000) for g in values], color=line.get_color(), alpha=.12)
                ax.set_title(title); ax.set_ylabel('Latency (µs)'); ax.set_yscale('log')
                ax.set_xscale('symlog', linthresh=1, base=4); ax.set_xlabel('Background CTAs per endpoint')
                ax.set_xticks(sorted({number(g['bg_ctas']) for g in loaded})); ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.grid(alpha=.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, -.015), ncol=3, fontsize=7, frameon=False)
        fig.text(.5, -.15 - .035 * (len(labels) // 3), 'Stress at achieved load, not matched traffic. Counter scopes and both endpoint rates: load_rates.csv.', ha='center', fontsize=8)
        fig.tight_layout(); save(fig, 'load')
    if payload:
        traces = defaultdict(list)
        for g in payload: traces[trace_id(g, 'payload')].append(g)
        fig, ax = plt.subplots(figsize=(6.2, 3.9))
        multi_campaign = len({g['campaign'] for g in payload}) > 1
        for values in traces.values():
            values.sort(key=lambda g: number(g['bytes']))
            x = [number(g['bytes']) for g in values]
            y = [metric(g, 'goodput_GB_s') for g in values]
            label = payload_label(values[0]) + (' [' + values[0]['campaign'] + ']' if multi_campaign else '')
            ax.errorbar(x, y, yerr=[[v - metric(g, 'goodput_GB_s', 'min') for g, v in zip(values, y)],
                                  [metric(g, 'goodput_GB_s', 'max') - v for g, v in zip(values, y)]],
                        marker='o', capsize=3, label=label)
        sizes = sorted({int(number(g['bytes'])) for g in payload})
        ax.set_xscale('log', base=2); ax.set_xticks(sizes, [str(n) + ' B' if n < 1024 else str(n // 1024) + ' KiB' if n < 1048576 else str(n // 1048576) + ' MiB' for n in sizes])
        ax.set_xlabel('Payload size'); ax.set_ylabel('Completed payload goodput (GB/s)')
        ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=8); ax.set_ylim(bottom=0)
        fig.text(.5, -.03, 'CTAs/contexts vary with size; GDAKI uses 32 threads and 8× iterations. See payload.csv.', ha='center', fontsize=8)
        fig.tight_layout(); save(fig, 'payload')
    return files


def export(summaries, output, include_partial=False, make_plots=True):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    groups, skipped, inputs, notes = read_groups(summaries, include_partial)
    if include_partial: notes.append('PARTIAL GROUPS INCLUDED by explicit option; inspect repeats columns before publication.')
    csv_write(output / 'all_valid_groups.csv', groups)
    csv_write(output / 'skipped_groups.csv', skipped, ['group_id', 'campaign', 'cell', 'reason'])
    oneop = select_oneop(groups, notes)
    oneop_rows = []
    for (campaign, path), modes in oneop:
        row = dict(campaign=campaign, path=path, **evidence(list(modes.values())))
        for mode in ('issue', 'put_completion', 'round_trip'):
            group = modes.get(mode, {})
            for quantile in ('p50', 'p99', 'p999'):
                row[mode + '_' + quantile + '_us'] = metric(group, quantile + '_ns', scale=1000)
            row[mode + '_repeats'] = group.get('n_valid')
            row[mode + '_protocol'] = group.get('completion_protocol')
        oneop_rows.append(row)
    table(output, 'oneop', oneop_rows, [('path', 'Path'), ('issue_p50_us', 'Issue'),
          ('put_completion_p50_us', 'Put+completion'), ('round_trip_p50_us', 'RTT')],
          'Microseconds; medians of per-run p50. Native protocols differ; tuned host-ack and GDRCopy GPU-ack variants remain separate.')
    capacity = prefer_paper_capacity(groups, notes)
    table(output, 'capacity', [rate_record(g) for g in capacity],
          [('path', 'Path'), ('workers', 'T'), ('rings', 'R'), ('chain', 'B'), ('contexts', 'Contexts'),
           ('producer_threads', 'Threads/CTA'), ('discipline', 'Disc.'), ('completed_Mmsg_s', 'Mmsg/s')],
          'Completed finite-work rates; worker count also changes QP count. Disc.0 flush windows; disc.2 doorbell aggregation.')
    loaded = [g for g in groups if g.get('mode') == 'latload' and g.get('family') != 'ucclep'
              and all(metric_complete(g, key) for key in ('p50_ns', 'p99_ns', 'completed_rate_mmsg_s', 'peer_completed_rate_mmsg_s'))]
    load_rows = []
    for g in sorted(loaded, key=lambda g: (g['campaign'], load_label(g), number(g['bg_ctas']))):
        load_rows.append(dict(campaign=g['campaign'], path=load_label(g), bg_ctas=g['bg_ctas'],
            bg_threads=g.get('bg_threads'), contexts=g.get('contexts'), probe_queue=g.get('probe_queue'),
            discipline=discipline(g), repeats=g.get('n_valid'),
            p50_us=metric(g, 'p50_ns', scale=1000), p99_us=metric(g, 'p99_ns', scale=1000),
            initiator_Mmsg_s=metric(g, 'completed_rate_mmsg_s'),
            responder_Mmsg_s=metric(g, 'peer_completed_rate_mmsg_s'),
            rate_scope=scope_label(g.get('rate_scope', '')), **evidence([g])))
    table(output, 'load_rates', load_rows, [('path', 'Path'), ('bg_ctas', 'CTAs'),
          ('p50_us', 'p50 us'), ('p99_us', 'p99 us'), ('initiator_Mmsg_s', 'Init. Mmsg/s'),
          ('responder_Mmsg_s', 'Resp. Mmsg/s'), ('rate_scope', 'Counter scope')],
          'Achieved load, not matched background traffic. Shared mini-proxy counters include probe completions, including bg0.')
    payload = [g for g in groups if g.get('cell', '').startswith('payload-')
               and g.get('mode') == 'msgrate' and metric_complete(g, 'goodput_GB_s')]
    table(output, 'payload', [rate_record(g) for g in sorted(payload, key=lambda g: (g['campaign'], payload_label(g), number(g['bytes'])))],
          [('path', 'Path'), ('bytes', 'Bytes'), ('ctas', 'CTAs'), ('producer_threads', 'Threads/CTA'),
           ('contexts', 'Contexts'), ('discipline', 'Disc.'), ('iters', 'Iterations'), ('goodput_GB_s', 'GB/s')],
          'Finite completed payload work. Resource policy changes with size; coarse samples do not locate an exact crossover.')
    figures = plots(output, oneop, capacity, loaded, payload, notes) if make_plots else []
    # Prevent a later partial/empty snapshot from leaving older figures beside
    # freshly generated tables. Only this exporter's eight known files qualify.
    for name in ('oneop', 'capacity', 'load', 'payload'):
        for ext in ('pdf', 'png'):
            filename = name + '.' + ext
            if filename not in figures:
                (output / filename).unlink(missing_ok=True)
    manifest = dict(inputs=inputs, include_partial=include_partial, policy='complete valid three-run groups' if not include_partial else 'valid runs including partial groups',
                    eligible_groups=len(groups), skipped_groups=skipped, notes=notes, figures=figures,
                    selections=dict(oneop=[g['group_id'] for key, modes in oneop for g in modes.values()],
                                    capacity=[g['group_id'] for g in capacity], load=[g['group_id'] for g in loaded],
                                    payload=[g['group_id'] for g in payload]))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    lines = ['# GB200 paper assets', '',
             'Values are medians of per-run metrics; plot ranges span independent runs. No raw samples or campaigns are pooled.', '',
             'Default eligibility requires exactly three planned, distinct valid repetitions, a complete group, and no invalid/incomplete runs. The source summaries supply per-run validity decisions; invalid and incomplete cells remain visible there.', '',
             'Tables: [one operation](oneop.csv), [capacity](capacity.csv), [loaded rates and scope](load_rates.csv), [payload](payload.csv). Matching `.tex` files are plain tabular fragments. CSVs link exact group IDs and result paths; [manifest](manifest.json) records input hashes and every selected group.', '',
             'Tuned mini-proxy host-acknowledgment and GDRCopy GPU-counter rows retain distinct labels and campaign identities. Native completion and RTT protocols differ across stacks. Worker, queue, thread and discipline fields report the measured configurations.', '',
             'Load plots use CTA count as a stress parameter. Both endpoint achieved rates are tabulated separately: shared mini-proxy counts include probe completions; reserved-ring mini-proxy, GIN and NVSHMEM count background completions. Batch/CQE publication quantizes these windows. Equal CTA counts do not establish equal traffic.', '',
             'Payload plots report completed payload GB/s, not counter bytes divided by kernel time. CTAs and contexts change with size; GDAKI uses 32 rather than 256 threads and eight times as many iterations in the planned matrix. Four coarse sizes cannot identify an exact saturation threshold.', '']
    if notes: lines += ['Export notes:', ''] + ['- ' + n for n in notes] + ['']
    for filename in figures:
        if filename.endswith('.png'): lines += ['![' + filename[:-4] + '](' + filename + ')', '']
    (output / 'README.md').write_text('\n'.join(lines))
    for note in notes: print('WARNING: ' + note, file=sys.stderr)
    return dict(output=str(output), eligible_groups=len(groups), skipped_groups=len(skipped),
                oneop_rows=len(oneop_rows), capacity_rows=len(capacity), load_rows=len(loaded),
                payload_rows=len(payload), figures=figures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--include-partial', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    print(json.dumps(export(args.summary, args.out or args.summary[0] / 'paper-assets',
                            args.include_partial, not args.no_plots), indent=2))
