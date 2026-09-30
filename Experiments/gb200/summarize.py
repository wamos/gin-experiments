#!/usr/bin/env python3
"""Summarize saved GB200 cell evidence, without running benchmarks.

Each campaign remains separate. Repeats are grouped only when exact cell flags,
resolved arguments/environment, CPU mask, endpoint identities and binary hashes
match. Statistics aggregate per-run percentiles; raw samples are never pooled.
Incomplete/failed cells remain in cells.csv and never enter group statistics.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
from urllib.parse import quote

METRICS = ['p50_ns','p99_ns','p999_ns','completed_rate_mmsg_s',
           'peer_completed_rate_mmsg_s','goodput_GB_s','sm_mhz']
LABELS = ['campaign','cell','family','mode','metric','bytes','local','transport',
          'payload_protocol','completion_protocol','payload_memory','queue_memory',
          'ring_placement','ack_placement','workers','rings','channels_per_worker','chain','contexts',
          'requested_atomic_memory',
          'requested_rc_qps','requested_dci_qps','bg_ctas','bg_threads','probe_queue','bg_pace_ns',
          'ctas','producer_threads','iters','warmup','cpu_mask','gpu','nic','rate_scope']

BACKGROUND_SCOPE = 'completed_background_in_probe_window'
SHARED_SCOPE = 'completed_shared_ring_in_probe_window_including_probes'
UCCLEP_RATE_SCOPE = 'completed_work_including_all_channel_quiet'
UCCLEP_UNSUPPORTED_SCOPE = 'enqueued_background_in_probe_window_unsupported'


def rate_scope(family, mode, opt):
    if family == 'ucclep':
        if mode == 'latload': return UCCLEP_UNSUPPORTED_SCOPE
        if mode == 'msgrate': return UCCLEP_RATE_SCOPE
    if mode == 'latload':
        # With fewer than two rings mini-proxy necessarily shares ring zero,
        # including when --probe-ring other was requested.
        if family == 'mproxy' and (opt.get('--probe-ring', 'other') == 'same'
                                   or int(opt.get('--rings', 1)) < 2):
            return SHARED_SCOPE
        return BACKGROUND_SCOPE
    return 'completed_work_over_timed_kernel' if 'msgrate' in mode else ''


def scope_label(scope):
    return {BACKGROUND_SCOPE: 'background only',
            SHARED_SCOPE: 'shared ring, includes probes',
            UCCLEP_RATE_SCOPE: 'finite work plus all-channel QUIET',
            UCCLEP_UNSUPPORTED_SCOPE: 'enqueue counter, unsupported',
            'completed_work_over_timed_kernel': 'timed kernel'}.get(scope, scope or '—')


def read_json(path):
    try:
        return json.loads(path.read_text()), None
    except (OSError, ValueError) as exc:
        return {}, f'{path.name}: {type(exc).__name__}: {exc}'



def audit_status(directory):
    """Validate the supplemental sidecar against the five saved input files.

    Absence is allowed and explicit. A sidecar can only restrict eligibility;
    its decision never replaces the original benchmark result.
    """
    path=directory/'audit.json'
    status=dict(audit_present=path.exists(),audit_valid=None,audit_hashmatched=None,
                audit_schema_valid=None,audit_errors=[],audit_path=str(path) if path.exists() else '')
    if not status['audit_present']: return status
    report,error=read_json(path)
    if error or not isinstance(report,dict):
        status.update(audit_schema_valid=False,audit_hashmatched=False,
                      audit_errors=[{'flag':'audit_unreadable','detail':error or 'expected a JSON object'}])
        return status
    status['audit_valid']=report.get('audit_valid') if isinstance(report.get('audit_valid'),bool) else None
    declared_errors=report.get('errors')
    hashes=report.get('inputs_sha256')
    schema_ok=(type(report.get('schema_version')) is int and report['schema_version']==1
               and isinstance(report.get('audit_valid'),bool)
               and isinstance(hashes,dict) and isinstance(declared_errors,list)
               and all(isinstance(e,dict) and isinstance(e.get('flag'),str) for e in declared_errors))
    status['audit_schema_valid']=schema_ok
    errors=[]
    if not schema_ok: errors.append({'flag':'audit_schema_invalid'})
    if isinstance(declared_errors,list):
        errors.extend({'flag':'audit_reported_error','detail':e} for e in declared_errors)
    if report.get('audit_valid') is not True:
        errors.append({'flag':'audit_reported_invalid'})
    matched=True
    for name in ('command.json','result.json','raw.log','before.json','after.json'):
        expected=hashes.get(name) if isinstance(hashes,dict) else None
        if not isinstance(expected,str) or re.fullmatch(r'[0-9a-f]{64}',expected) is None:
            errors.append({'flag':'audit_input_hash_missing_or_invalid','file':name});matched=False
            continue
        try:
            actual=hashlib.sha256((directory/name).read_bytes()).hexdigest()
        except OSError as exc:
            errors.append({'flag':'audit_input_unreadable','file':name,'detail':str(exc)});matched=False
            continue
        if actual!=expected:
            errors.append({'flag':'audit_input_hash_mismatch','file':name,'expected':expected,'actual':actual});matched=False
    status.update(audit_hashmatched=matched,audit_errors=errors)
    return status


def numeric(value):
    return isinstance(value, (int,float)) and not isinstance(value,bool) and math.isfinite(value)


def options(arguments):
    answer = {}
    i = 0
    while i < len(arguments):
        word = str(arguments[i])
        if word.startswith('--'):
            if '=' in word:
                key, value = word.split('=',1)
                answer[key] = value
            elif i+1 < len(arguments) and not str(arguments[i+1]).startswith('--'):
                answer[word] = str(arguments[i+1]); i += 1
            else:
                answer[word] = True
        i += 1
    return answer


def without(arguments, flags):
    out=[]; i=0
    while i < len(arguments):
        item=str(arguments[i]); key=item.split('=',1)[0]
        if key in flags:
            if '=' not in item and i+1 < len(arguments) and not str(arguments[i+1]).startswith('--'):
                i+=1
        else:
            out.append(item)
        i+=1
    return out


def benchmark_args(command, binary):
    for index, part in enumerate(command):
        if Path(str(part)).name == binary:
            return without(command[index+1:], {'--dump','--stages-file'})
    return []


def binary_identities(log):
    identities=[]
    try:
        with log.open(errors='replace') as stream:
            for line in stream:
                match=re.search(r'\[gb200-rank\]\s+(\{.*\})',line)
                if match:
                    try:
                        data=json.loads(match[1])
                        identities.append({k:data.get(k) for k in ('rank','host','binary','sha256')})
                    except ValueError:
                        pass
    except OSError:
        pass
    return sorted(identities,key=lambda x:(str(x['rank']),str(x['host'])))


def metric_kind(mode):
    if mode in {'issue','wqecost','internal_cost'}: return 'issue'
    if mode=='rtt': return 'round_trip'
    if mode=='latload': return 'loaded_round_trip'
    if mode=='ack': return 'handoff_ack'
    if 'msgrate' in mode: return 'message_rate'
    return 'put_completion'


def labels(campaign, command, result, argv):
    c=command.get('cell',{}); env=command.get('settings',{}).get('env',{})
    f=c.get('family',''); mode=c.get('mode',''); opt=options(argv or c.get('args',[]))
    m=result.get('metrics',{}); first=(result.get('rows') or result.get('sample_rows_in_raw_log') or [{}])[0]
    transport=m.get('transport',first.get('transport',''))
    local=bool(c.get('local',False)); metric=metric_kind(mode)
    payload='pointer'; completion='unspecified'; payload_mem='gpu'; queue_mem='unspecified'
    uc_geometry=re.fullmatch(r'ucclep_T(\d+)_C(\d+)',transport) if f=='ucclep' else None
    if f=='mgda':
        payload='inline_wqe' if opt.get('--inline','on')=='on' else 'pointer_wqe'
        completion='one_cqe' if mode!='rtt' else 'returned_data_word'
        queue_mem=opt.get('--sq-loc','gpu')
    elif f=='gin':
        payload='inline_putValue' if opt.get('--putvalue') else 'pointer_put'
        completion='context_flush' if mode!='putc_ctr' else 'context_counter'
        if mode in {'rtt','latload'}: payload='putValue_with_signal'; completion='remote_signal_reply'
        payload_mem='host' if opt.get('--hostbuf') else 'gpu'
    elif f=='ibgda':
        completion='proxy_quiet' if env.get('NVSHMEM_IB_ENABLE_IBGDA')=='0' else 'all_qp_quiet'
        if mode in {'rtt','latload'}: payload='putmem_with_signal'; completion='remote_signal_reply'
        elif mode in {'p_lat','msgrate_p'}: payload='scalar_p'
        if mode.startswith('internal_'): completion='internal_'+completion
    elif f=='mproxy':
        payload='inline_descriptor' if opt.get('--inline','off')=='on' else 'pointer_descriptor'
        completion='gpu_counter' if opt.get('--compl','host')=='gpu' else 'host_counter'
        if opt.get('--worker')=='fifo-only': completion='descriptor_consumption_ack'
        elif mode in {'rtt','latload'}: completion='returned_data_word'
        payload_mem=opt.get('--buf','gpu'); queue_mem='cpu_verbs'
    elif f=='ucclep':
        payload='pointer_descriptor'; queue_mem='library_default_fifo'
        completion={'issue':'same_channel_quiet_outside_sample',
                    'putc':'same_channel_quiet', 'rtt':'returned_data_word',
                    'msgrate':'all_channel_quiet_in_timed_interval'}.get(mode,'unsupported')
    return dict(campaign=campaign.name,cell=c.get('name',command.get('_dirname','')),
        family=f,mode=mode,metric=metric,bytes=m.get('bytes',int(opt.get('--bytes',8))),
        local=local,transport=transport,payload_protocol=payload,completion_protocol=completion,
        payload_memory=payload_mem,queue_memory=queue_mem,
        ring_placement=opt.get('--ring-loc','pinned') if f=='mproxy' else '',
        ack_placement=('gpu_gdrcopy' if opt.get('--compl')=='gpu' else opt.get('--ack-loc','pinned')) if f=='mproxy' else '',
        workers=opt.get('--threads',1) if f=='mproxy' else int(uc_geometry[1]) if uc_geometry else env.get('NCCL_GIN_PROXY_NTHREADS','') if f=='gin' and env.get('NCCL_GIN_TYPE')=='2' else '',
        rings=opt.get('--rings',1) if f=='mproxy' else int(uc_geometry[1])*int(uc_geometry[2]) if uc_geometry else '',
        channels_per_worker=int(uc_geometry[2]) if uc_geometry else '',
        chain=opt.get('--chain',1) if f=='mproxy' else 'library_dynamic' if f=='ucclep' else '',
        contexts=opt.get('--contexts',1) if f=='gin' else '',
        requested_atomic_memory=('pinned_host' if env.get('UCCL_ATOMICS_USE_HOST_MEMORY')=='1' else 'library_probe') if f=='ucclep' else '',
        requested_rc_qps=env.get('NVSHMEM_IBGDA_NUM_RC_PER_PE','') if f=='ibgda' else '',
        requested_dci_qps=env.get('NVSHMEM_IBGDA_NUM_DCI','') if f=='ibgda' else '',
        bg_ctas=int(opt.get('--bg-ctas',first.get('bg_ctas',0))),
        bg_threads=opt.get('--bg-threads',256) if mode=='latload' else '',
        probe_queue=opt.get('--probe-ctx',opt.get('--probe-ring','')),
        bg_pace_ns=opt.get('--bg-pace-ns',0),ctas=opt.get('--ctas',1),
        producer_threads=opt.get('--cta-threads',first.get('threads',1)) if f in {'mproxy','ucclep'} and mode in {'ack','msgrate'} else opt.get('--threads',1) if f not in {'mproxy','ucclep'} else 1,
        iters=c.get('iters',''),warmup=c.get('warmup',''),
        cpu_mask=command.get('settings',{}).get('cpu_mask',''),gpu=env.get('CUDA_VISIBLE_DEVICES',''),
        nic=env.get('UCCL_IB_HCA',opt.get('--dev','')) if f=='ucclep' else opt.get('--dev',env.get('NCCL_IB_HCA','') if f=='gin' else env.get('NVSHMEM_HCA_LIST','')),
        rate_scope=rate_scope(f,mode,opt))


def collect(campaigns):
    cells=[]; notes=[]
    for campaign in sorted({Path(p).resolve() for p in campaigns}):
        if not campaign.is_dir(): raise ValueError(f'campaign directory does not exist: {campaign}')
        manifest, manifest_error=read_json(campaign/'manifest.json')
        if manifest_error: notes.append(f'{campaign.name}: {manifest_error}')
        directories=sorted({p.parent for p in campaign.glob('*/command.json')} |
                           {p.parent for p in campaign.glob('*/result.json')})
        for directory in directories:
            cmd,cmd_error=read_json(directory/'command.json')
            result,result_error=read_json(directory/'result.json')
            review={}; review_applied=False; review_warning=''
            review_path=directory/'validation-review.json'
            if review_path.exists():
                review,review_error=read_json(review_path)
                actual_hash=hashlib.sha256((directory/'result.json').read_bytes()).hexdigest() if (directory/'result.json').exists() else None
                if review_error:
                    review_warning='validation review unreadable: '+review_error
                elif review.get('result_sha256')!=actual_hash:
                    review_warning='validation review ignored: result SHA256 mismatch'
                elif not isinstance(review.get('valid'),bool) or not isinstance(review.get('extra_flags'),list):
                    review_warning='validation review ignored: invalid decision schema'
                else:
                    review_applied=True
            effective_valid=review['valid'] if review_applied else result.get('valid')
            effective_flags=review['extra_flags'] if review_applied else result.get('extra_flags',[])
            c=cmd.get('cell',{}); cmd['_dirname']=directory.name
            argv=benchmark_args(cmd.get('command',[]),c.get('binary',''))
            row=labels(campaign,cmd,result,argv)
            issues=[]
            unsupported_ucclep=row['family']=='ucclep' and row['mode'] not in {'issue','putc','rtt','msgrate'}
            if unsupported_ucclep: issues.append('unsupported UCCL-EP mode; loaded counters/readiness count enqueues')
            if cmd_error: issues.append(cmd_error)
            if result_error: issues.append(result_error)
            if result.get('errors'): issues.append('errors: '+json.dumps(result['errors'],sort_keys=True))
            if effective_flags: issues.append('extra_flags: '+json.dumps(effective_flags,sort_keys=True))
            if result and effective_valid is not True: issues.append('effective result.valid is not true')
            if result and result.get('exit_code')!=0: issues.append(f'exit_code={result.get("exit_code")}')
            supplemental=audit_status(directory)
            if supplemental['audit_present']:
                if supplemental['audit_errors']:
                    issues.append('supplemental audit: '+json.dumps(supplemental['audit_errors'],sort_keys=True))
                if result.get('valid') is not True:
                    issues.append('supplemental audit cannot rescue original result.valid')
            sv=result.get('sample_validity',{})
            dump=result.get('sample_dump',{})
            if sv.get('valid') is False: issues.append('sample_validity failed')
            if dump and dump.get('valid') is not True: issues.append('sample_dump failed')
            if result and row['metric']!='message_rate':
                if not (sv.get('raw_verified') is True or dump.get('valid') is True):
                    issues.append('raw sample verification not provided')
            identities=binary_identities(directory/'raw.log')
            provenance_flags=[review_warning] if review_warning else []
            if not identities: provenance_flags.append('binary identity not provided; group isolated')
            signature=dict(campaign=str(campaign),cell=c,args=argv,
                environment=cmd.get('settings',{}).get('env',{}),cpu_mask=row['cpu_mask'],
                binary_identities=identities,
                identity_missing_cell=str(directory) if not identities else None)
            encoded=json.dumps(signature,sort_keys=True,separators=(',',':'))
            group_id=hashlib.sha256(encoded.encode()).hexdigest()[:16]
            status='valid' if not issues else 'incomplete' if not (directory/'result.json').exists() else 'invalid'
            m=result.get('metrics',{})
            validation=result.get('validation',{})
            sample_count=dump.get('sample_count') if dump.get('valid') else sv.get('observed_raw_count') if sv.get('raw_verified') else None
            row.update(status=status,valid=status=='valid',group_id=group_id,rep=cmd.get('rep',''),
                expected_repeats=manifest.get('repeats',''),exit_code=result.get('exit_code',''),
                p50_ns=m.get('p50_ns'),p99_ns=m.get('p99_ns'),p999_ns=m.get('p999_ns'),
                sm_mhz=m.get('sm_mhz'),goodput_GB_s=m.get('goodput_GB_per_second'),
                completed_rate_mmsg_s=None if unsupported_ucclep else m.get('bg_win_mmps') if row['mode']=='latload' else m.get('messages_per_second',0)/1e6 if row['metric']=='message_rate' else None,
                peer_completed_rate_mmsg_s=m.get('bg_peer_win_mmps') if row['mode']=='latload' and not unsupported_ucclep else None,
                reported_bg_win_mmsg_s=m.get('bg_win_mmps'),reported_peer_bg_win_mmsg_s=m.get('bg_peer_win_mmps'),
                verified_sample_count=sample_count,expected_sample_count=sv.get('expected_raw_count'),
                sample_status=sv.get('status','not_provided'),dump_status=dump.get('status','not_provided'),
                validation_status=validation.get('status','not_provided'),validation_scope=validation.get('scope',''),
                payload_status=validation.get('payload_status',validation.get('status','not_provided')),
                errors=json.dumps(issues),diagnostic_flags=json.dumps(result.get('diagnostic_flags',[])),
                original_valid=result.get('valid'),original_extra_flags=json.dumps(result.get('extra_flags',[])),
                effective_extra_flags=json.dumps(effective_flags),validation_review_applied=review_applied,
                audit_present=supplemental['audit_present'],audit_valid=supplemental['audit_valid'],
                audit_hashmatched=supplemental['audit_hashmatched'],audit_schema_valid=supplemental['audit_schema_valid'],
                audit_errors=json.dumps(supplemental['audit_errors'],sort_keys=True),audit_path=supplemental['audit_path'],
                validation_review_path=str(review_path) if review_path.exists() else '',
                validation_review_result_sha256=review.get('result_sha256',''),
                provenance_flags=json.dumps(provenance_flags),
                started_ns=cmd.get('started_ns'),finished_ns=result.get('finished_ns'),
                campaign_path=str(campaign),cell_path=str(directory),
                command_path=str(directory/'command.json'),result_path=str(directory/'result.json'),
                log_path=str(directory/'raw.log'),samples_path=str(directory/'samples.txt') if (directory/'samples.txt').exists() else '',
                configuration_json=encoded,wire_json=json.dumps(result.get('wire',{}),sort_keys=True))
            cells.append(row)
    return cells,notes


def group_cells(cells):
    buckets=defaultdict(list)
    for cell in cells: buckets[cell['group_id']].append(cell)
    groups=[]
    for group_id,runs in buckets.items():
        valid=[r for r in runs if r['valid']]
        if not valid: continue
        row={k:valid[0].get(k,'') for k in LABELS}
        row.update(group_id=group_id,n_valid=len(valid),n_invalid=sum(r['status']=='invalid' for r in runs),
            n_incomplete=sum(r['status']=='incomplete' for r in runs),expected_repeats=valid[0]['expected_repeats'],
            reps=json.dumps([r['rep'] for r in valid]),
            sample_counts=json.dumps([r['verified_sample_count'] for r in valid]),
            validation_scopes=json.dumps(sorted({r['validation_scope'] for r in valid})),
            result_paths=json.dumps([r['result_path'] for r in valid]),
            command_paths=json.dumps([r['command_path'] for r in valid]),
            configuration_json=valid[0]['configuration_json'])
        row['repetition_status']='complete' if isinstance(row['expected_repeats'],int) and len(valid)==row['expected_repeats'] and len({r['rep'] for r in valid})==len(valid) else 'partial'
        for key in METRICS:
            values=[r[key] for r in valid if numeric(r.get(key))]
            for suffix,fn in [('median',statistics.median),('min',min),('max',max)]:
                row[key+'_'+suffix]=fn(values) if values else None
            row[key+'_n']=len(values)
        groups.append(row)
    return sorted(groups,key=lambda r:(r['campaign'],r['metric'],r['cell'],r['group_id']))


def csv_write(path, rows, first=()):
    columns=list(first)
    for row in rows:
        for key in row:
            if key not in columns: columns.append(key)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader();writer.writerows(rows)


def link(path, output, title):
    return '['+title+']('+quote(os.path.relpath(path,output),safe='/._-')+')'


def md(value):
    return str(value).replace('|','\\|').replace('\n',' ')


def number(value, scale=1):
    return f'{value/scale:.3f}' if numeric(value) else '—'


def markdown(output,cells,groups,notes,figures):
    valid=sum(r['valid'] for r in cells)
    lines=['# GB200 measurements', '',
        f'{valid} valid completed cells, {sum(r["status"]=="invalid" for r in cells)} invalid cells, '
        f'{sum(r["status"]=="incomplete" for r in cells)} incomplete cells at collection time.', '',
        'Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. '
        'Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. '
        'Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.', '',
        'Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.', '',
        'When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.', '',
        'Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.', '',
        '[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)', '']
    if notes:
        lines += ['Collection notes:','']+['- '+md(n) for n in notes]+['']
    for campaign in sorted({r['campaign_path'] for r in cells}):
        lines.append('- Campaign '+link(Path(campaign)/'manifest.json',output,Path(campaign).name))
    lines.append('')
    for title,kindset in [('Latency',{'issue','put_completion','round_trip','handoff_ack'}),
                          ('Loaded round trip',{'loaded_round_trip'}),('Message rate',{'message_rate'})]:
        selected=[r for r in groups if r['metric'] in kindset]
        if not selected: continue
        lines += ['## '+title,'']
        if title=='Message rate':
            lines += ['| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |',
                      '|---|---:|---:|---:|---|']
        elif title=='Loaded round trip':
            lines += ['| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Reported completed Mmsg/s | Counter scope | Evidence |',
                      '|---|---:|---:|---:|---:|---:|---|---|']
        else:
            lines += ['| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |',
                      '|---|---:|---:|---:|---:|---|']
        for r in selected:
            evidence=', '.join(link(p,output,'r'+str(rep)) for p,rep in zip(json.loads(r['result_paths']),json.loads(r['reps'])))
            ident=md(r['campaign']+' / '+r['cell'])
            count=f'{r["n_valid"]}/{r["expected_repeats"] or "?"}'
            if title=='Message rate':
                rate='{} [{}, {}]'.format(*(number(r['completed_rate_mmsg_s_'+s]) for s in ('median','min','max')))
                lines.append(f'| {ident} | {count} | {rate} | {number(r["goodput_GB_s_median"])} | {evidence} |')
            else:
                latency='{} [{}, {}]'.format(*(number(r['p50_ns_'+s],1000) for s in ('median','min','max')))
                rates = f' {number(r["completed_rate_mmsg_s_median"])} | {scope_label(r["rate_scope"])} |' if title=='Loaded round trip' else ''
                lines.append(f'| {ident} | {count} | {latency} | {number(r["p99_ns_median"],1000)} | {number(r["p999_ns_median"],1000)} |{rates} {evidence} |')
        lines.append('')
    if any(r['local'] for r in cells):
        lines += ['Local FIFO cells measure enqueue or GPU-observed consumption acknowledgment. Their validation checks queue accounting; no remote network payload is checked.','']
    if any(r['family']=='ucclep' for r in cells):
        lines += ['UCCL-EP issue samples time only the enqueue, with same-channel QUIET outside each sample; put completion includes same-channel QUIET. Its finite message-rate interval includes all-channel QUIET after the puts. RTT validates the returned word at both endpoints. Worker/channel counts come from the recorded transport label; requested atomic memory describes signaling storage, not payload or FIFO placement. UCCL-EP loaded mode is unsupported because its readiness and window counters report enqueues; such cells remain invalid and their raw counters never enter completed-rate columns.','']
    if any(r['mode']=='latload' for r in cells):
        lines += ['GIN and NVSHMEM count completed background work during the probe window. Mini-proxy excludes a reserved probe ring, but its shared-ring counter includes probe completions. A shared-ring zero-background point therefore still reports probe traffic. CSV preserves both endpoints’ raw reported rates and labels the counter scope; no probe-subtraction estimate is substituted. These measured stress levels are not comparisons at equal background traffic.','']
    for figure in figures:
        lines += ['!['+figure.stem+']('+figure.name+')','']
    (output/'README.md').write_text('\n'.join(lines))


def plot(output,groups):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return [], ['matplotlib unavailable; CSV and Markdown outputs were generated.']
    files=[]
    oneop=[g for g in groups if g['metric'] in {'issue','put_completion','round_trip'} and numeric(g['p50_ns_median'])]
    if oneop:
        fig,axes=plt.subplots(1,3,figsize=(18,max(4,len(oneop)*.22)),squeeze=False)
        for ax,metric in zip(axes[0],('issue','put_completion','round_trip')):
            points=[g for g in oneop if g['metric']==metric]
            names=[g['campaign']+' / '+g['cell'] for g in points]
            vals=[g['p50_ns_median']/1000 for g in points]
            low=[(g['p50_ns_median']-g['p50_ns_min'])/1000 for g in points]
            high=[(g['p50_ns_max']-g['p50_ns_median'])/1000 for g in points]
            ax.barh(range(len(points)),vals,xerr=[low,high],capsize=3)
            ax.set_yticks(range(len(points)),names,fontsize=7);ax.invert_yaxis()
            ax.set_title(metric.replace('_',' '));ax.set_xlabel('Per-run p50 (µs), median and range')
            ax.grid(axis='x',alpha=.2)
        fig.tight_layout();path=output/'oneop.png';fig.savefig(path,dpi=160);plt.close(fig);files.append(path)
    loaded=[g for g in groups if g['mode']=='latload' and numeric(g['completed_rate_mmsg_s_median'])]
    if loaded:
        traces=defaultdict(list)
        for g in loaded:
            sig=json.loads(g['configuration_json'])
            sig['cell']['name']=re.sub(r'-bg\d+$','',sig['cell']['name'])
            sig['cell']['args']=without(sig['cell'].get('args',[]),{'--bg-ctas','--allow-oversub'})
            sig['args']=without(sig['args'],{'--bg-ctas','--allow-oversub'})
            traces[json.dumps(sig,sort_keys=True)].append(g)
        scopes=sorted({g['rate_scope'] for g in loaded})
        fig,axes=plt.subplots(1,len(scopes),figsize=(9*len(scopes),5),squeeze=False)
        for ax,scope in zip(axes[0],scopes):
            for items in traces.values():
                if items[0]['rate_scope'] != scope: continue
                items.sort(key=lambda g:g['bg_ctas'])
                ax.plot([g['completed_rate_mmsg_s_median'] for g in items],
                        [g['p50_ns_median']/1000 for g in items],'o-',
                        label=items[0]['campaign']+' / '+re.sub(r'-bg\d+$','',items[0]['cell']))
            ax.set_title('Counter scope: '+scope_label(scope))
            ax.set_xlabel('Initiator reported completions (Mmsg/s)');ax.set_ylabel('Median per-run RTT p50 (µs)')
            ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();path=output/'load.png';fig.savefig(path,dpi=160);plt.close(fig);files.append(path)
    return files,[]


def summarize(campaigns, output, make_plots=False):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    cells,notes=collect(campaigns);groups=group_cells(cells)
    csv_write(output/'cells.csv',cells,['campaign','cell','rep','status','valid','exit_code','group_id'])
    csv_write(output/'groups.csv',groups,['campaign','cell','group_id','n_valid','expected_repeats','repetition_status'])
    (output/'groups.json').write_text(json.dumps(groups,indent=2,allow_nan=False))
    figures=[]
    if make_plots:
        figures,plot_notes=plot(output,groups);notes+=plot_notes
    markdown(output,cells,groups,notes,figures)
    return dict(cells=len(cells),valid=sum(c['valid'] for c in cells),groups=len(groups),
                incomplete=sum(c['status']=='incomplete' for c in cells),output=str(output),notes=notes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaigns',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--plots',action='store_true',help='Optional matplotlib PNGs')
    args=parser.parse_args()
    print(json.dumps(summarize(args.campaigns,args.out,args.plots),indent=2))
