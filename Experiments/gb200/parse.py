#!/usr/bin/env python3
"""Parse one two-rank GB200 benchmark invocation, without third-party packages.

parse_log(text, family, mode, expected_iters) checks LOG evidence only. The runner
must also require process exit 0. Aggregate rows prove their declared iteration
count, not the contents of an external sample dump: use parse_sample_dump for it.
Only the one-operation and proxy modes are supported; seam/cycle/multi-rank campaigns need their own
contracts. 'gbps' in the source means GB/s, not gigabits/s.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

COMMON = ("mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,"
          "p50_ns,p99_ns,pe,sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,"
          "mean_ns,p50_first_ns,bg_ctas,bg_mmps").split(',')
WINDOW = "bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots".split(',')
MG_LAT = ("impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,"
          "transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic").split(',')
MG_RATE = ("impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,mops,"
           "sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic").split(',')
MG_STAGE = ("impl,host,db_order,poll_order,inline,bytes,iter,stage_wqe_ns,"
            "stage_db_ns,stage_wait_ns,stage_seen_ns,stage_retire_ns").split(',')
STRING_FIELDS = {'impl', 'mode', 'host', 'transport', 'uar', 'sqloc', 'gpu_bdf', 'nic'}
ALIASES = {'mgda': 'mgda', 'minigda': 'mgda', 'mini-gda': 'mgda',
           'mproxy': 'mproxy', 'mini-proxy': 'mproxy', 'gin': 'gin',
           'gdaki': 'gin', 'ginproxy': 'gin', 'gin_proxy': 'gin',
           'ibgda': 'ibgda', 'nvshmem': 'ibgda', 'ibrc': 'ibgda',
           'ucclep': 'ucclep', 'uccl-ep': 'ucclep'}
NV_MODES = {'put_lat','p_lat','wqecost','sig_lat','rtt','latload','msgrate',
            'msgrate_p','internal_lat','internal_cost','internal_msgrate',
            'internal_vlat','internal_sqlat'}
OTHER_MODES = {'issue','putc','putc_ctr','rtt','latload','msgrate','ack'}
UCCLEP_MODES = {'issue','putc','rtt','msgrate'}
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
TAG = re.compile(r'^\s*\[(?:[^\],]+),(\d+)\]<(stdout|stderr)>:\s?')
KV = re.compile(r'\b([A-Za-z_][\w.-]*)=([^\s,]+)')


def _lines(text):
    for number, raw in enumerate(text.splitlines(), 1):
        line = ANSI.sub('', raw).strip()
        rank = stream = None
        while True:
            match = TAG.match(line)
            if not match:
                break
            rank, stream = int(match[1]), match[2]
            line = line[match.end():]
        yield number, line.strip(), rank, stream


def _value(value):
    if re.fullmatch(r'[+-]?\d+', value):
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def _kv(line):
    return {key: _value(value) for key, value in KV.findall(line)}


def _stats(samples):
    ordered = sorted(samples)
    def q(p):
        return ordered[min(len(ordered)-1, int(len(ordered)*p))]
    return dict(sample_count=len(samples), min_ns=ordered[0], p10_ns=q(.1),
                p50_ns=q(.5), p90_ns=q(.9), p99_ns=q(.99), p999_ns=q(.999),
                max_ns=ordered[-1], mean_ns=sum(ordered)/len(ordered))


def _mode(value, family):
    value = value.removeprefix('mproxy_') if family == 'mproxy' else value
    value = value.removeprefix('gin_') if family == 'gin' else value
    value = value.removeprefix('ucclep_') if family == 'ucclep' else value
    return value.removesuffix('_pv') if family == 'gin' else value


def _matches(actual, requested, family):
    actual, requested = _mode(actual, family), _mode(requested, family)
    return actual == requested or (family == 'mgda' and requested == 'msgrate'
                                  and actual in {'msgrate_rr','msgrate_packed',
                                                 'msgrate_warp','msgrate_multi'})


def parse_log(text, family, mode, expected_iters):
    """Return rows, unified metrics, validation, diagnostics, and log validity.

    validation.status: passed | failed | missing | not_provided | not_checked.
    sample_validity.status: passed (raw samples) | declared_only (aggregate)
      | not_applicable (rate) | failed. Missing mandatory checker output is an
    error; absent checker output for FIFO-only and exempt modes is explicit.
    """
    family = ALIASES.get(family.lower(), family.lower())
    expected_iters = int(expected_iters)
    if family not in {'mgda','mproxy','gin','ibgda','ucclep'}:
        raise ValueError(f'unsupported family: {family}')
    if expected_iters <= 0:
        raise ValueError('expected_iters must be positive')
    wanted = _mode(mode, family)
    allowed = ({'lat','issue','rtt','msgrate'} if family == 'mgda' else
               NV_MODES if family == 'ibgda' else
               UCCLEP_MODES if family == 'ucclep' else OTHER_MODES)
    errors, warnings, records, stages, validations, rtt_checks = [], [], [], [], [], []
    bgready, diagnostics, headers, local_checks = [], [], [], []
    def error(flag, line=None, **details):
        item = {'flag': flag, **details}
        if line is not None:
            item['line'] = line
        errors.append(item)
    if wanted not in allowed:
        error('unsupported_mode', mode=wanted)
    for number, line, rank, stream in _lines(text):
        if not line:
            continue
        loc = {'line_number': number, 'mpi_rank': rank, 'stream': stream, 'text': line}
        # Do not match harmless occurrences such as 'err=0', error counter names,
        # a usage line listing exit codes, or 'CQE err or timeout' with no error.
        # UCCL's atomic-registration capability probe returns false on this
        # exact diagnostic; UcclProxy then allocates mapped pinned-host memory.
        # Payload, later runtime failures and the runner's exit gate still apply.
        optional_probe = family == 'ucclep' and re.fullmatch(
            r'\[RDMA\] atomic buffer probe failed on NIC \S+ '
            r'\(bytes=\d+, errno=\d+: [^\n]+\)', line)
        if optional_probe:
            warnings.append({'flag': 'atomic_registration_probe_fallback', **loc})
        fatal = (re.search(r'\b(?:FATAL|FAIL|ERROR)\b', line) or
                 re.search(r'\b(?:kernel error|WC error|worker error|RDMA error|seam drain error|MPI_ABORT|MPI_Abort|Segmentation fault|segmentation fault|Aborted|core dumped)\b', line) or
                 re.search(r'\[(?:gin_bench|bench)\] (?:CUDA|NCCL) \S+:\d+', line) or
                 re.search(r'(?:unknown (?:arg|mode)|need exactly 2 ranks|need >= 2 PEs|no device API / GIN|built without gdrcopy|--compl gpu unavailable)', line) or
                 re.search(r'\bibv_post_send rc=[1-9]\d*', line) or
                 re.search(r'\b(?:failed|failure|timed out|non-zero exit code|nonzero exit|exited on signal)\b', line, re.I))
        if fatal and not optional_probe:
            error('runtime_error', line, line_number=number)
        if 'BGREADY timeout' in line:
            error('background_ready_timeout', line, line_number=number)
        if re.search(r'(?:cannot write|could not open dump|\[mgda\] stages-file)', line):
            error('artifact_write_error', line, line_number=number)
        if 'GEOM OVERSUBSCRIBED' in line:
            warnings.append({'flag': 'oversubscribed', **loc})
            if '--allow-oversub: continuing' not in line:
                error('oversubscribed_unapproved', line)
        if 'WARNING' in line or 'WARN ' in line:
            warnings.append({'flag': 'library_warning', **loc})
        if re.search(r'\bAFFINITY\b.*\bok=0\b', line):
            error('affinity_failed', line)
        if any(mark in line for mark in ('BGREADY', 'GEOM ', 'AFFINITY ', 'OPTS ',
                                         'ACK ', 'LOCAL ', 'SHARED_', 'CLOCK ', 'WIN ',
                                         'ginType=', 'SIGSTATE', 'gdrcopy ', 'LOCAL_VALIDATE')):
            diagnostics.append({**loc, 'fields': _kv(line)})
        if 'BGREADY' in line and 'timeout' not in line:
            bgready.append({**loc, 'fields': _kv(line)})
        if re.search(r'\bVALIDATE\b', line):
            validations.append({**loc, **_kv(line)})
        if re.search(r'\bLOCAL_VALIDATE\b', line):
            local_checks.append({**loc, **_kv(line)})
        if family == 'mgda' and '[mgda] RTT ' in line:
            check = {**loc, **_kv(line)}
            rtt_checks.append(check)
            if check.get('flag') != check.get('expect') or check.get('err') != 0:
                error('rtt_progress_failed', line)
        try:
            columns = next(csv.reader([line]))
        except csv.Error:
            continue
        if len(columns) < 2:
            continue
        if columns[:2] == ['impl','host'] or columns[:2] == ['mode','host']:
            headers.append(columns)
            continue
        first = columns[0]
        row_family = ('mgda' if first == 'minigda' else
                      'mproxy' if first.startswith('mproxy_') else
                      'gin' if first.startswith('gin_') else
                      'ucclep' if first.startswith('ucclep_') else
                      'ibgda' if first in NV_MODES else None)
        if row_family != family:
            continue
        is_stage = family == 'mgda' and len(columns) >= 3 and re.fullmatch(r'\d+', columns[2])
        if is_stage:
            schema = MG_STAGE
        elif family == 'mgda':
            if len(columns) < 3:
                error('malformed_row', line)
                continue
            schema = MG_RATE if columns[2].startswith('msgrate') else MG_LAT
        else:
            schema = COMMON + WINDOW if family == 'ucclep' or len(columns) >= 29 else COMMON
        if len(columns) != len(schema):
            # Preserve appended metadata, but never quietly accept truncated data.
            if len(columns) < len(schema) or (family != 'mgda' and len(columns) not in {24,29}):
                error('column_count', line, expected=len(schema), actual=len(columns))
                continue
        row = {}
        bad_numeric = False
        for key, value in zip(schema, columns):
            if key in STRING_FIELDS:
                row[key] = value
            else:
                row[key] = _value(value)
                if not isinstance(row[key], (int,float)) or not math.isfinite(row[key]):
                    error('invalid_numeric_field', line, column=key, value=value)
                    bad_numeric = True
        row['_raw_columns'] = columns
        row['_line_number'], row['_mpi_rank'] = number, rank
        if len(columns) > len(schema):
            row['_extra_columns'] = columns[len(schema):]
        if bad_numeric:
            continue
        if is_stage:
            stages.append(row)
        elif _matches(row['mode'], wanted, family):
            records.append(row)
        else:
            error('unexpected_mode_row', line, actual=row['mode'], expected=wanted)

    if not records:
        error('missing_rows')
    is_rate = wanted.startswith('msgrate') or wanted == 'internal_msgrate'
    samples = {'status': 'not_applicable' if is_rate else 'declared_only',
               'valid': True, 'expected_iters': expected_iters, 'raw_verified': False,
               'expected_raw_count': None, 'observed_raw_count': None}
    metrics = {}
    if family == 'mgda' and not is_rate:
        samples['expected_raw_count'] = expected_iters
        samples['observed_raw_count'] = len(records)
        indexes = [row['iter'] for row in records]
        if len(records) != expected_iters:
            error('sample_count', expected=expected_iters, actual=len(records))
        if sorted(indexes) != list(range(expected_iters)):
            error('sample_indices', expected=f'0..{expected_iters-1}', actual_count=len(indexes))
        if any(not isinstance(row['dev_ns'], int) or not 0 < row['dev_ns'] < 2**63 for row in records):
            error('invalid_sample_value')
        valid_values = [row['dev_ns'] for row in records if isinstance(row['dev_ns'], int) and 0 < row['dev_ns'] < 2**63]
        if valid_values:
            metrics.update(_stats(valid_values))
        samples['status'] = 'passed'
        samples['raw_verified'] = True
        identities = {(row['host'], row['bytes'], row['transport'], row['db_order'],
                       row['poll_order'], row['sqloc'], row['inline'], row['nic']) for row in records}
        if len(identities) > 1:
            error('mixed_sample_configurations')
    elif records:
        if len(records) != 1:
            error('aggregate_row_count', expected=1, actual=len(records))
        row = records[0]
        if family != 'mgda':
            if row['iters'] != expected_iters:
                error('declared_iters', expected=expected_iters, actual=row['iters'])
            expected_msgs = expected_iters * (row['ctas']*row['threads'] if is_rate or wanted == 'ack' else 1)
            if row['msgs'] != expected_msgs:
                error('message_count', expected=expected_msgs, actual=row['msgs'])
            samples['expected_raw_count'] = expected_msgs if wanted == 'ack' else expected_iters
            if not is_rate:
                percentiles = [row[k] for k in ('min_ns','p10_ns','p50_ns','p90_ns','p99_ns','p999_ns','max_ns')]
                if percentiles != sorted(percentiles) or not all(0 < x < 2**63 for x in percentiles):
                    error('invalid_percentiles')
                if not row['min_ns'] <= row['mean_ns'] <= row['max_ns']:
                    error('invalid_mean')
                metrics.update({key: row[key] for key in COMMON if key.endswith('_ns')})
            if row['ms'] <= 0:
                error('invalid_elapsed_time')
            if family == 'ucclep' and is_rate and row['mmps'] <= 0:
                error('invalid_rate')
            metrics.update(messages_per_second=row['mmps']*1e6,
                           goodput_GB_per_second=row['gbps'], elapsed_ms=row['ms'])
            for key in WINDOW:
                if key in row:
                    metrics[key] = row[key]
            if wanted == 'latload' and row['bg_ctas'] > 0:
                # GB200 campaigns load both endpoints. GIN/NVSHMEM print no PE
                # inside this message, so preserve mpirun's rank tag as evidence.
                ready_ranks = {d['fields'].get('pe', d['mpi_rank']) for d in bgready
                               if d['fields'].get('ctas') == row['bg_ctas']}
                if not {0, 1}.issubset(ready_ranks):
                    error('background_ready_endpoints_missing',
                          expected_ranks=[0, 1], observed_ranks=sorted(str(r) for r in ready_ranks))
                if 'bg_win_mmps' not in row or 'bg_peer_win_mmps' not in row:
                    error('completed_window_rate_not_provided')
                elif row['bg_win_mmps'] <= 0:
                    error('background_no_progress')
                if 'bg_peer_win_mmps' in row and row['bg_peer_win_mmps'] <= 0:
                    error('peer_background_no_progress')
        else:
            if row['elapsed_ns'] <= 0 or row['mops'] <= 0 or row['posts'] <= 0:
                error('invalid_rate')
            metrics.update(messages_per_second=row['mops']*1e6,
                           goodput_GB_per_second=row['mops']*row['bytes']/1000,
                           elapsed_ms=row['elapsed_ns']/1e6, messages=row['posts'])
            # expected_iters is not cfg.posts: output posts is TOTAL across QPs.
            samples['expected_raw_count'] = None
    if records:
        metrics['sm_mhz'] = records[0]['sm_mhz']
        metrics['bytes'] = records[0]['bytes']
        metrics['transport'] = records[0]['transport']
        if any(row['sm_mhz'] <= 0 for row in records):
            warnings.append({'flag': 'effective_sm_clock_not_measured'})

    fifo = family == 'mproxy' and (any(row.get('transport','').endswith('_fo') for row in records)
                                   or any('worker=fifo-only' in d['text'] for d in diagnostics))
    local = family == 'mproxy' and (any('_local' in row.get('transport','') for row in records)
                                    or any('[mproxy] LOCAL ' in d['text'] for d in diagnostics))
    exempt = family == 'ibgda' and wanted in {'p_lat','msgrate_p'}
    requires_payload = not fifo and not exempt and not (family == 'mgda' and wanted == 'rtt')
    validation = {'status': 'not_provided', 'required': requires_payload,
                  'records': validations, 'protocol_records': rtt_checks + local_checks,
                  'scope': 'payload', 'checked': 0, 'mismatched': 0}
    for record in validations:
        if 'mismatched' not in record or not isinstance(record['mismatched'], int):
            error('malformed_validation', record['text'])
        elif record['mismatched'] != 0:
            error('payload_mismatch', record['text'])
        if record.get('mode') and not _matches(str(record['mode']), wanted, family):
            error('validation_mode_mismatch', record['text'])
        if family == 'ucclep' and (not isinstance(record.get('checked'), int) or record['checked'] <= 0):
            error('payload_check_empty', record['text'])
    validation['mismatched'] = sum(r.get('mismatched',0) for r in validations if isinstance(r.get('mismatched',0), int))
    validation['checked'] = sum(r.get('checked', r.get('slots',0)) for r in validations
                                if isinstance(r.get('checked',r.get('slots',0)), int))
    if fifo or exempt:
        validation.update(status='not_checked', scope='fifo_only_no_network' if fifo else 'source_checker_exempts_mode')
        if local:
            validation.update(status='passed', required=True, scope='local_fifo_accounting',
                              payload_status='not_checked')
            allocated = re.search(r'_R(\d+)_', records[0]['transport']) if records else None
            expected_rings = int(allocated[1]) if allocated else None
            seen_rings = [r.get('ring') for r in local_checks]
            if expected_rings is None or sorted(str(x) for x in seen_rings) != sorted(str(x) for x in range(expected_rings)):
                error('local_validation_records_missing', expected_rings=expected_rings,
                      observed_rings=seen_rings)
                validation['status'] = 'missing'
            for check in local_checks:
                fields = ('expected', 'head', 'tail', 'consumed', 'completed')
                if not all(isinstance(check.get(k), int) and check[k] >= 0 for k in fields):
                    error('malformed_local_validation', check['text'])
                elif any(check[k] != check['expected'] for k in fields[1:]):
                    error('local_accounting_mismatch', check['text'])
                if check.get('mismatched', 0) != 0 or check.get('ok', 1) != 1:
                    error('local_accounting_mismatch', check['text'])
            accounted = sum(r.get('expected', 0) for r in local_checks
                            if isinstance(r.get('expected', 0), int))
            validation.update(rings_checked=len(local_checks), accounted_events=accounted)
            if records and accounted < records[0]['msgs']:
                error('local_accounting_short', accounted=accounted,
                      measured_messages=records[0]['msgs'])
    elif family == 'mgda' and wanted == 'rtt':
        validation['scope'] = 'rtt_progress_flags'
        validation['required'] = True
        # RTT logs come from BOTH endpoints, unlike normal payload validation.
        if len(rtt_checks) != 2 or len({r.get('rank',r.get('mpi_rank')) for r in rtt_checks}) != 2:
            error('rtt_progress_records_missing', expected=2, actual=len(rtt_checks))
            validation['status'] = 'missing'
        else:
            validation['status'] = 'passed'
    elif validations:
        validation['status'] = 'passed' if validation['checked'] > 0 else 'not_checked'
        if requires_payload and validation['checked'] <= 0:
            error('payload_check_empty')
        if family in {'gin','mproxy','ucclep'} and wanted in {'rtt','latload'}:
            ranks = {r.get('pe',r.get('mpi_rank')) for r in validations}
            if not {0,1}.issubset(ranks):
                error('validation_endpoints_missing', observed_ranks=sorted(str(x) for x in ranks))
    elif requires_payload:
        validation['status'] = 'missing'
        error('validation_missing')
    validation_flags = {'malformed_validation','payload_mismatch','rtt_progress_failed',
                        'validation_mode_mismatch','payload_check_empty','validation_endpoints_missing',
                        'malformed_local_validation','local_accounting_mismatch','local_accounting_short'}
    if any(item['flag'] in validation_flags for item in errors):
        validation['status'] = 'failed'
    sample_flags = {'missing_rows','column_count','invalid_numeric_field','unexpected_mode_row',
                    'sample_count','sample_indices','invalid_sample_value','mixed_sample_configurations',
                    'aggregate_row_count','declared_iters','message_count','invalid_percentiles','invalid_mean',
                    'invalid_elapsed_time','invalid_rate'}
    if any(item['flag'] in sample_flags for item in errors):
        samples['status'], samples['valid'], samples['raw_verified'] = 'failed', False, False
    return {'family': family, 'mode': wanted, 'valid': not errors,
            'row_count': len(records), 'rows': records, 'stage_rows': stages,
            'headers': headers, 'metrics': metrics, 'validation': validation,
            'sample_validity': samples, 'errors': errors, 'warnings': warnings,
            'diagnostic_flags': list(dict.fromkeys(item['flag'] for item in errors+warnings)),
            'diagnostics': diagnostics, 'background_ready_count': len(bgready),
            'exit_status_verified': False}


def parse_sample_dump(text, expected_count, family=None):
    """Validate scalar GIN/NVSHMEM dumps or indexed mini-proxy/UCCL-EP dumps.

    For multi-producer mproxy ack, expected_count = iters * ctas * threads.
    Empty/missing/malformed/nonfinite/nonpositive data fail. Zero-byte rate
    statistics are NOT latency dumps and should not be passed to this function.
    """
    samples, indexes, errors, formats = [], [], [], set()
    for number, line, rank, stream in _lines(text):
        if not line or line in {'iter,ns','iter,dev_ns','ns'}:
            continue
        columns = next(csv.reader([line]))
        if len(columns) not in {1,2}:
            errors.append({'flag':'malformed_sample','line_number':number,'text':line})
            continue
        formats.add(len(columns))
        try:
            if len(columns) == 2:
                indexes.append(int(columns[0]))
            value = int(columns[-1])
            if not 0 < value < 2**63:
                raise ValueError('nonpositive or wrapped timer')
            samples.append(value)
        except ValueError:
            errors.append({'flag':'invalid_sample','line_number':number,'text':line})
    if len(samples) != int(expected_count):
        errors.append({'flag':'sample_count','expected':int(expected_count),'actual':len(samples)})
    if len(formats) > 1:
        errors.append({'flag':'mixed_sample_formats'})
    if indexes and sorted(indexes) != list(range(int(expected_count))):
        errors.append({'flag':'sample_indices'})
    return {'valid':not errors, 'status':'passed' if not errors else 'failed',
            'raw_verified':not errors, 'expected_count':int(expected_count),
            'sample_count':len(samples), 'errors':errors,
            'metrics':_stats(samples) if samples else {}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--family', required=True)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--iters', required=True, type=int)
    parser.add_argument('--dump', type=Path)
    parser.add_argument('--compact', action='store_true')
    args = parser.parse_args()
    result = parse_log(args.log.read_text(errors='replace'), args.family, args.mode, args.iters)
    if args.dump:
        count = result['sample_validity']['expected_raw_count']
        result['dump'] = parse_sample_dump(args.dump.read_text(errors='replace'), count)
        result['valid'] = result['valid'] and result['dump']['valid']
    if args.compact:
        result.pop('rows', None)
        result.pop('stage_rows', None)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result['valid'] else 1)
