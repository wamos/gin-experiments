#!/usr/bin/env python3
"""Audit saved GB200 evidence without launching jobs or changing result.json.

  python3 Experiments/gb200/audit.py RESULTS_DIR [RESULTS_DIR ...] \
      --fallback-stage-manifest results/gb200/20260913-build-final/stage-manifest.json \
      --write

Embedded campaign stage manifests take precedence over an explicit fallback.
--write creates/replaces only audit.json sidecars, never original decisions.
An audit pass supplements, and never rescues, an original invalid result.
Only completed cells (those with result.json) are read during a live campaign.
"""
import argparse
from collections import Counter
import csv
import math
import hashlib
import json
from pathlib import Path
import re

from parse import _lines

SCHEMA_VERSION = 1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def audit_occupancy(before, after, env, ranks_expected, fail):
    """Require idle selected-GPU snapshots bracketing each completed run.

    Snapshot evidence cannot locate another process's start within the timed
    kernel. An occupied after-snapshot therefore rejects an uncontended claim
    conservatively, without changing the original measurement result.
    """
    selector = str(env.get('CUDA_VISIBLE_DEVICES', '')).strip()
    observations = {'selector': selector, 'memory_threshold_mib': 64,
                    'scope': 'Before and after snapshots, not continuous monitoring.',
                    'snapshots': []}
    if re.fullmatch(r'[0-9]+', selector) is None:
        fail('gpu_occupancy_selector_invalid', selector=selector,
             expected='one physical GPU index, as supplied by the runner')
        return observations
    index = int(selector)
    for phase, snapshot in (('before', before), ('after', after)):
        for rank in sorted(ranks_expected):
            endpoint = 'local' if rank == 0 else 'peer'
            data = snapshot.get(endpoint, {})
            where = {'phase': phase, 'endpoint': endpoint, 'gpu_index': index}
            observation = dict(where, time_ns=data.get('time_ns'))
            observations['snapshots'].append(observation)
            queries = {}
            for field in ('gpus', 'processes'):
                query = data.get(field)
                if (not isinstance(query, dict) or type(query.get('rc')) is not int
                        or query['rc'] != 0 or not isinstance(query.get('stdout'), str)):
                    fail('gpu_occupancy_query_failed', **where, query=field,
                         rc=query.get('rc') if isinstance(query, dict) else None)
                    observation[field+'_query_valid'] = False
                else:
                    queries[field] = query['stdout']
                    observation[field+'_query_valid'] = True
            if 'gpus' not in queries:
                continue
            rows = list(csv.reader(queries['gpus'].splitlines(), skipinitialspace=True))
            selected = [row for row in rows if row and row[0].strip() == str(index)]
            if len(selected) != 1 or len(selected[0]) < 5 or not selected[0][1].strip():
                fail('gpu_occupancy_selected_row_invalid', **where, rows=selected)
                observation['selected_rows'] = selected
                continue
            row = selected[0]
            uuid = row[1].strip()
            observation.update(gpu_uuid=uuid, gpu_row=row)
            try:
                memory = float(row[4])
                if not math.isfinite(memory) or memory < 0:
                    raise ValueError('nonfinite or negative memory')
            except (ValueError, TypeError):
                fail('gpu_occupancy_memory_invalid', **where, observed=row[4])
            else:
                observation['memory_used_mib'] = memory
                if memory > 64:
                    fail('gpu_occupancy_memory_busy', **where, gpu_uuid=uuid,
                         memory_used_mib=memory, maximum_idle_mib=64)
            if 'processes' not in queries:
                continue
            process_rows = [r for r in csv.reader(queries['processes'].splitlines(),
                                                skipinitialspace=True) if r]
            if any(len(r) < 4 or not r[0].strip() for r in process_rows):
                fail('gpu_occupancy_process_records_invalid', **where)
            processes = [r for r in process_rows if r[0].strip() == uuid]
            observation['selected_processes'] = processes
            if processes:
                fail('gpu_occupancy_selected_process', **where, gpu_uuid=uuid,
                     processes=processes)
    return observations


def audit_cell(cell_dir, stage_manifest=None):
    """Return a supplemental audit. stage_manifest is a rows list or JSON path.

    Checks selected-GPU occupancy before/after, rank identities/hashes/environment,
    per-rank transport evidence,
    explicit two-PE/one-NIC NVSHMEM queue counts, and finite-rate packet bounds.
    Does not claim shared-library contents were rehashed at execution time.
    """
    cell_dir = Path(cell_dir)
    paths = {name: cell_dir/name for name in ('command.json', 'result.json', 'raw.log', 'before.json', 'after.json')}
    inputs = {name: sha(path) for name, path in paths.items() if path.is_file()}
    errors, warnings, observed = [], [], {}
    def fail(flag, **details):
        errors.append({'flag': flag, **details})
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        return {'schema_version': SCHEMA_VERSION, 'cell': str(cell_dir), 'audit_valid': False,
                'eligible_for_analysis': False, 'errors': [{'flag':'missing_evidence','files':missing}],
                'warnings': [], 'inputs_sha256': inputs}
    command = json.loads(paths['command.json'].read_text())
    original = json.loads(paths['result.json'].read_text())
    before = json.loads(paths['before.json'].read_text())
    after = json.loads(paths['after.json'].read_text())
    settings, cell = command['settings'], command['cell']
    env = settings['env']
    ranks_expected = {0} if cell['local'] else {0, 1}
    lines = list(_lines(paths['raw.log'].read_text(errors='replace')))
    by_rank = {rank: [] for rank in ranks_expected}
    rank_records = []
    for number, line, tag, stream in lines:
        if tag in by_rank:
            by_rank[tag].append(line)
        elif cell['local'] and tag is None:
            by_rank[0].append(line)
        if not line.startswith('[gb200-rank] '):
            continue
        try:
            record = json.loads(line[len('[gb200-rank] '):])
            rank = int(record['rank'])
        except (ValueError, KeyError, TypeError):
            fail('malformed_rank_record', line=number)
            continue
        record = dict(record, mpi_tag=tag, line=number)
        rank_records.append(record)
        if tag is not None and tag != rank:
            fail('rank_tag_mismatch', line=number, rank=rank, tag=tag)
    rank_counts = Counter(int(r['rank']) for r in rank_records)
    if rank_counts != Counter({rank: 1 for rank in ranks_expected}):
        fail('rank_records_mismatch', expected=sorted(ranks_expected), observed=dict(rank_counts))
    if isinstance(stage_manifest, (str, Path)):
        manifest_path = Path(stage_manifest)
        inputs['stage_manifest:'+str(manifest_path)] = sha(manifest_path)
        stage_manifest = json.loads(manifest_path.read_text())
    expected_hashes = {row['relative']: row['sha256'] for row in stage_manifest or []}
    binary_key = 'bin/' + cell['binary']
    expected_sha = expected_hashes.get(binary_key)
    if expected_sha is None:
        fail('binary_missing_from_stage_manifest', binary=binary_key)
    actual_hashes = set()
    for record in rank_records:
        rank = int(record['rank'])
        actual_hashes.add(record.get('sha256'))
        endpoint = 'local' if rank == 0 else 'peer'
        if record.get('host') != before.get(endpoint, {}).get('host'):
            fail('rank_host_mismatch', rank=rank, observed=record.get('host'), expected=before.get(endpoint, {}).get('host'))
        if Path(record.get('binary', '')).name != cell['binary']:
            fail('rank_binary_name_mismatch', rank=rank, expected=cell['binary'], observed=record.get('binary'))
        if record.get('sha256') != expected_sha:
            fail('rank_binary_hash_mismatch', rank=rank, expected=expected_sha, observed=record.get('sha256'))
        if record.get('env') != env:
            fail('rank_environment_mismatch', rank=rank)
        if record.get('cpu_mask') != settings['cpu_mask']:
            fail('rank_cpu_mask_mismatch', rank=rank)
    if len(actual_hashes) > 1:
        fail('endpoint_binary_hash_mismatch', hashes=sorted(str(v) for v in actual_hashes))
    observed['ranks'] = rank_records
    observed['expected_binary_sha256'] = expected_sha
    observed['gpu_occupancy'] = audit_occupancy(before, after, env, ranks_expected, fail)

    def matches(rank, pattern, flags=0):
        return [m for line in by_rank[rank] if (m := re.search(pattern, line, flags))]

    if cell['family'] == 'ibgda':
        queues = {}
        for rank in sorted(ranks_expected):
            if env.get('NVSHMEM_IB_ENABLE_IBGDA') == '1':
                for label, pattern in (
                        ('gpu_handler', r'NIC handler will be GPU\.'),
                        ('ibgda_init', r'Successfully initialized the transport: IBGDA\.')):
                    count = len(matches(rank, pattern))
                    if count != 1: fail('nvshmem_backend_record_count', rank=rank, record=label, count=count)
                dci = matches(rank, r'Creating (\d+) DCI QPs(?: \(shared: (\d+), exclusive: (\d+)\))?')
                rc = matches(rank, r'Creating (\d+) RC QPs')
                queues[rank] = {'dci': [int(m[1]) for m in dci], 'rc': [int(m[1]) for m in rc]}
                for label, records, variable in (
                        ('dci', dci, 'NVSHMEM_IBGDA_NUM_DCI'),
                        ('rc', rc, 'NVSHMEM_IBGDA_NUM_RC_PER_PE')):
                    if len(records) != 1:
                        fail('nvshmem_queue_record_count', rank=rank, queue=label, count=len(records))
                        continue
                    requested = env.get(variable)
                    if requested is None:
                        fail('nvshmem_queue_request_missing', rank=rank, variable=variable)
                        continue
                    value = int(records[0][1])
                    automatic = label == 'dci' and int(requested) <= 0
                    if (automatic and value <= 0) or (not automatic and value != int(requested)):
                        fail('nvshmem_queue_count_mismatch', rank=rank, queue=label, requested=int(requested), observed=value)
                    queues[rank][label+'_request'] = 'automatic' if automatic else int(requested)
                if len(dci) == 1 and dci[0][2] is not None:
                    shared, exclusive = int(dci[0][2]), int(dci[0][3])
                    queues[rank].update(shared_dci=shared, exclusive_dci=exclusive)
                    if shared + exclusive != int(dci[0][1]):
                        fail('nvshmem_dci_partition_mismatch', rank=rank)
                    requested_shared = env.get('NVSHMEM_IBGDA_NUM_SHARED_DCI')
                    if requested_shared is not None and shared != int(requested_shared):
                        fail('nvshmem_shared_dci_mismatch', rank=rank, requested=int(requested_shared), observed=shared)
            elif len(matches(rank, r'Successfully initialized the transport: ibrc\b', re.I)) != 1:
                fail('ibrc_backend_unconfirmed', rank=rank)
        if queues and len({tuple(v['dci']) for v in queues.values()}) > 1:
            fail('nvshmem_endpoint_dci_mismatch')
        observed['nvshmem_queues'] = queues
    elif cell['family'] == 'gin':
        gin_types = {}
        for rank in sorted(ranks_expected):
            found = matches(rank, r'\[gin_bench\] rank (\d+) ginType=(\d+) .*deviceApi=(\d+)')
            gin_types[rank] = [{'rank':int(m[1]), 'gin_type':int(m[2]), 'device_api':int(m[3])} for m in found]
            if len(found) != 1 or any(int(m[1]) != rank or m[2] != env.get('NCCL_GIN_TYPE') or int(m[3]) < 1 for m in found):
                fail('gin_backend_mismatch', rank=rank, expected=env.get('NCCL_GIN_TYPE'), observed=gin_types[rank])
        observed['gin'] = gin_types
    elif cell['family'] == 'ucclep':
        uccl = {}
        requested_nic = env.get('UCCL_IB_HCA')
        if not requested_nic:
            fail('ucclep_nic_request_missing')
        if env.get('UCCL_ATOMICS_USE_HOST_MEMORY') != '1':
            fail('ucclep_host_atomics_request_missing')
        if env.get('UCCL_EP_TRANSPORT') not in (None, '', 'rdma'):
            fail('ucclep_unexpected_transport', observed=env.get('UCCL_EP_TRANSPORT'))
        for rank in sorted(ranks_expected):
            selected = matches(rank, r'\[RDMA\] Selected NIC (\S+) .*CUDA device (\d+), NUMA node (-?\d+)')
            registered = matches(rank, r'\[Proxy\] Registered atomic_buffer_ptr MR: addr=0x[0-9a-fA-F]+, len=(\d+)')
            affinity = matches(rank, r'\[bench\] AFFINITY thread=(\d+) cpu=(-?\d+) numa=(-?\d+) pe=(\d+) tid=(\d+) allowed=(\S+)')
            uccl[rank] = {'nics': [m[1] for m in selected], 'cuda_devices':[int(m[2]) for m in selected],
                          'numa_nodes':[int(m[3]) for m in selected], 'atomic_mr_bytes':[int(m[1]) for m in registered],
                          'affinity':[{'thread':int(m[1]), 'cpu':int(m[2]), 'numa':int(m[3]), 'pe':int(m[4]), 'tid':int(m[5]), 'allowed':m[6]} for m in affinity]}
            if len(selected) != 1 or any(m[1] != requested_nic or int(m[2]) != 0 for m in selected):
                fail('ucclep_rdma_nic_mismatch', rank=rank, expected=requested_nic, observed=uccl[rank])
            if len(registered) != 1 or any(int(m[1]) <= 0 for m in registered):
                fail('ucclep_atomic_mr_unconfirmed', rank=rank)
            # The reviewed T1 harness creates one worker on each endpoint.
            # ibp3s0 is the current platform's first Grace NUMA-domain NIC.
            if len(affinity) != 1 or any(int(m[1]) != 0 or int(m[4]) != rank for m in affinity):
                fail('ucclep_worker_affinity_unconfirmed', rank=rank)
            if requested_nic == 'ibp3s0' and any(int(m[2]) != 0 or int(m[3]) != 0 or m[6] != '0' for m in affinity):
                fail('ucclep_worker_affinity_mismatch', rank=rank, expected={'cpu':0, 'numa':0, 'allowed':'0'}, observed=uccl[rank]['affinity'])
        observed['ucclep'] = uccl
        observed['ucclep_memory_policy'] = {
            'atomic_signaling_requested':'mapped_pinned_host', 'payload_source_contract':'GPU',
            'basis':'Explicit recorded environment and reviewed UCCL source; hash matches are checked separately.',
            'allocation_type_directly_logged':False,
            'limitation':'The force-host branch does not print its allocation type; this is not an independent pointer-residency measurement.'}

    if not cell['local'] and cell['mode'] == 'msgrate':
        rows = original.get('rows', [])
        if len(rows) != 1 or not isinstance(rows[0].get('msgs'), int) or rows[0]['msgs'] <= 0:
            fail('rate_message_count_unavailable')
        else:
            expected = rows[0]['msgs']
            # Each separate RDMA write requires at least one packet, even when
            # send WRs are chained. Larger payloads can use multiple packets.
            # Counters include setup/teardown; this is only a lower bound.
            if not isinstance(rows[0].get('bytes'), int) or rows[0]['bytes'] < 8:
                fail('unsupported_rate_packet_contract', bytes=rows[0].get('bytes'))
            requested_nic = env.get('UCCL_IB_HCA') if cell['family'] == 'ucclep' else None
            if requested_nic is None:
                args = command.get('command', [])
                if '--dev' in args: requested_nic = args[args.index('--dev')+1]
                else: requested_nic = env.get('NVSHMEM_HCA_LIST', '').split(':')[0]
            packet_observations = {}
            for endpoint, counter in (('local','port_xmit_packets'), ('peer','port_rcv_packets')):
                port = requested_nic + ':1'
                try:
                    delta = after[endpoint]['ports'][port]['counters'][counter] - before[endpoint]['ports'][port]['counters'][counter]
                except (KeyError, TypeError):
                    fail('rate_packet_counter_missing', endpoint=endpoint, port=port, counter=counter)
                    continue
                packet_observations[endpoint] = delta
                if delta < expected:
                    fail('rate_packets_below_message_count', endpoint=endpoint, observed=delta, minimum=expected)
            observed['rate_packet_bound'] = {'measured_messages':expected, 'packets':packet_observations,
                                              'scope':'Snapshot interval includes setup, warmup and teardown; necessary bound only.'}
    result = {'schema_version': SCHEMA_VERSION, 'cell': str(cell_dir),
              'audit_tool_sha256': sha(__file__), 'original_valid': bool(original.get('valid')),
              'audit_valid': not errors, 'eligible_for_analysis': bool(original.get('valid')) and not errors,
              'errors': errors, 'warnings': warnings, 'observed': observed, 'inputs_sha256': inputs,
              'scope':'Supplemental identity, GPU occupancy, geometry, backend and finite-rate packet audit; original parser, exit and payload decisions retained.'}
    return result


def audit_campaign(campaign_dir, fallback_stage_manifest=None, write=False):
    """Audit completed cells; optionally write cell audit.json and campaign audit.json."""
    campaign_dir = Path(campaign_dir)
    manifest_path = campaign_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    stage_manifest = manifest.get('stage_manifest')
    source = {'kind':'embedded', 'path':str(manifest_path), 'sha256':sha(manifest_path)}
    if not stage_manifest:
        if fallback_stage_manifest is not None:
            fallback = Path(fallback_stage_manifest)
            stage_manifest = json.loads(fallback.read_text())
            source = {'kind':'explicit_fallback', 'path':str(fallback), 'sha256':sha(fallback)}
        else:
            source = {'kind':'missing'}
    reports = []
    for result_path in sorted(campaign_dir.glob('*/result.json')):
        report = audit_cell(result_path.parent, stage_manifest)
        report['stage_manifest_source'] = source
        report['campaign_manifest_sha256'] = sha(manifest_path)
        if write:
            destination = result_path.with_name('audit.json')
            destination.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
        reports.append(report)
    summary = {'schema_version':SCHEMA_VERSION, 'campaign':str(campaign_dir),
               'audit_tool_sha256':sha(__file__), 'stage_manifest_source':source,
               'completed_cells_audited':len(reports),
               'audit_passed':sum(r['audit_valid'] for r in reports),
               'eligible_for_analysis':sum(r['eligible_for_analysis'] for r in reports),
               'flags':dict(Counter(error['flag'] for report in reports for error in report['errors'])),
               'cells':[{'cell':r['cell'], 'original_valid':r.get('original_valid'),
                         'audit_valid':r['audit_valid'], 'eligible_for_analysis':r['eligible_for_analysis'],
                         'errors':r['errors']} for r in reports]}
    if write:
        (campaign_dir/'audit.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaigns', type=Path, nargs='+')
    parser.add_argument('--fallback-stage-manifest', type=Path)
    parser.add_argument('--write', action='store_true', help='Write supplemental audit.json sidecars only')
    args = parser.parse_args()
    summaries = [audit_campaign(p, args.fallback_stage_manifest, args.write) for p in args.campaigns]
    print(json.dumps(summaries, indent=2, sort_keys=True))
    raise SystemExit(0 if all(s['completed_cells_audited'] and not s['flags'] for s in summaries) else 1)


if __name__ == '__main__':
    main()
