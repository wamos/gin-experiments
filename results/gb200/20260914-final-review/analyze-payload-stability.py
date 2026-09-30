import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
OUT = Path('/tmp/gb200-final-payload-stability-review')
OUT.mkdir(exist_ok=True)
INPUTS = {}

def text(path):
    content = path.read_bytes()
    INPUTS[str(path)] = hashlib.sha256(content).hexdigest()
    return content.decode()

def obj(path):
    return json.loads(text(path))

def require(value, reason):
    if not value:
        raise ValueError(reason)

def options(args):
    parsed, i = {}, 0
    while i < len(args):
        key = args[i]
        if key.startswith('--'):
            if i+1 < len(args) and not args[i+1].startswith('--'):
                parsed[key] = args[i+1]; i += 1
            else:
                parsed[key] = True
        i += 1
    return parsed

def gpu_ids(snapshot):
    return {endpoint: next(row[1].strip() for row in csv.reader(
        snap['gpus']['stdout'].splitlines(), skipinitialspace=True) if row[0] == '0')
        for endpoint, snap in snapshot.items()}

def campaign(name, count):
    path = ROOT/'results/gb200'/name
    manifest, status = obj(path/'manifest.json'), obj(path/'status.json')
    require(status.get('complete') is True, name+' not complete')
    require(status.get('completed_cells') == count, name+' wrong completed cell count')
    aggregate_audit = obj(path/'audit.json')
    require(aggregate_audit['completed_cells_audited'] == count, name+' audit incomplete')
    results = sorted(path.glob('r*/result.json'))
    require(len(results) == count, name+' result count mismatch')
    by_name = {c['name']:c for c in manifest['cells']}
    rows = []
    for result_path in results:
        directory = result_path.parent
        result, command, audit = obj(result_path), obj(directory/'command.json'), obj(directory/'audit.json')
        before, after = obj(directory/'before.json'), obj(directory/'after.json')
        raw = text(directory/'raw.log')
        cell = command['cell']
        require(cell == by_name[cell['name']], str(directory)+' command/manifest differ')
        checks = []
        if not result.get('valid') or result.get('exit_code') != 0: checks.append('original_result_invalid')
        if not audit.get('audit_valid') or not audit.get('eligible_for_analysis'): checks.append('audit_invalid')
        for filename, expected in audit.get('inputs_sha256',{}).items():
            candidate = directory/filename
            require(candidate.is_file(), 'Missing audit input '+str(candidate))
            actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
            if actual != expected: checks.append('audit_hash_mismatch:'+filename)
        rank_rows = []
        for line in raw.splitlines():
            if '[gb200-rank] ' in line:
                rank_rows.append(json.loads(line.split('[gb200-rank] ',1)[1]))
        binary_hashes = {entry['rank']:entry['sha256'] for entry in rank_rows}
        require(set(binary_hashes) == {'0','1'}, 'Missing rank hashes '+str(directory))
        parsed = result.get('rows',[])
        require(len(parsed) == 1, 'Missing/extra data row '+str(directory))
        row = parsed[0]
        arg = options(cell['args'])
        ctas = int(arg.get('--ctas','1'))
        threads = int(arg.get('--cta-threads','1') if cell['family']=='mproxy' else arg.get('--threads','1'))
        producers = ctas*threads
        iterations, warmup = cell['iters'], cell['warmup']
        size = cell.get('bytes',8)
        expected = producers*iterations
        for key, value in {'bytes':size,'ctas':ctas,'threads':threads,'iters':iterations,'msgs':expected}.items():
            if row.get(key) != value: checks.append('finite_shape_mismatch:'+key)
        duration, rate, goodput = row['ms'], row['mmps'], row['gbps']
        if any(not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0 for v in (duration,rate,goodput)):
            checks.append('invalid_rate_or_event_time')
        else:
            derived_rate = expected/(duration*1000)
            derived_goodput = expected*size/(duration*1e6)
            if abs(rate-derived_rate) > .000051+abs(rate)*.000051/duration:
                checks.append('rate_event_numerator_mismatch')
            if abs(goodput-derived_goodput) > .000051+abs(goodput)*.000051/duration:
                checks.append('goodput_event_numerator_mismatch')
        port = manifest['options']['nic']+':1'
        wire = {}
        for endpoint in ('local','peer'):
            a = after[endpoint]['ports'][port]['counters']
            b = before[endpoint]['ports'][port]['counters']
            wire[endpoint] = {key:a[key]-b[key] for key in a if key in b}
        tx = wire['local']['port_xmit_packets']; rx = wire['peer']['port_rcv_packets']
        txbytes = 4*wire['local']['port_xmit_data']; rxbytes = 4*wire['peer']['port_rcv_data']
        if min(tx,rx) < expected: checks.append('packets_below_timed_write_count')
        if min(txbytes,rxbytes) < expected*size: checks.append('bytes_below_timed_payload')
        if gpu_ids(before) != gpu_ids(after): checks.append('gpu_identity_changed')
        whole_writes = producers*(iterations+warmup+(2 if cell['family']=='mproxy' else 0))
        rows.append({
            'campaign':name,'cell':cell['name'],'rep':command['rep'],'family':cell['family'],
            'valid':not checks,'checks':checks,'original_valid':result.get('valid'),
            'audit_valid':audit.get('audit_valid'),'bytes':size,'ctas':ctas,'threads':threads,
            'producers':producers,'iters':iterations,'warmup':warmup,'useful_messages':expected,
            'useful_bytes':expected*size,'duration_ms':duration,'mmsg_s':rate,'goodput_GB_s':goodput,
            'sm_mhz':row.get('sm_mhz'),'workers':int(arg.get('--threads','1')) if cell['family']=='mproxy'
                else int(command['settings']['env'].get('NCCL_GIN_PROXY_NTHREADS','1')) if cell['family']=='gin' else None,
            'contexts':int(arg['--contexts']) if '--contexts' in arg else None,
            'disc':int(arg.get('--disc','0')) if cell['family']=='gin' else None,
            'requested_rc':command['settings']['env'].get('NVSHMEM_IBGDA_NUM_RC_PER_PE') if cell['family']=='ibgda' else None,
            'requested_dci':command['settings']['env'].get('NVSHMEM_IBGDA_NUM_DCI') if cell['family']=='ibgda' else None,
            'requested_rings':int(arg['--rings']) if '--rings' in arg else None,
            'requested_chain':int(arg['--chain']) if '--chain' in arg else None,
            'reported_queues':row.get('queues'),'reported_producers_per_queue':row.get('producers_per_queue'),
            'reported_queue_slots':row.get('queue_slots'),'source_full_write_count':whole_writes,
            'tx_packets':tx,'rx_packets':rx,'tx_bytes':txbytes,'rx_bytes':rxbytes,
            'minimum_packet_over_timed_writes':min(tx,rx)/expected,
            'minimum_counter_bytes_over_timed_useful_bytes':min(txbytes,rxbytes)/(expected*size),
            'exact_mproxy_8B_full_packet_accounting':tx==rx==whole_writes if cell['family']=='mproxy' and size==8 else None,
            'binary_hashes':binary_hashes,'gpu_ids':gpu_ids(before),'cell_definition':cell,
            'settings':command['settings'],'validation':result.get('validation'),
            'audit_errors':audit.get('errors'),'result_path':str(result_path),
        })
    return rows

def group(rows):
    grouped = collections.defaultdict(list)
    for row in rows: grouped[row['cell']].append(row)
    return dict(sorted(grouped.items()))

def csv_write(name, rows):
    with (OUT/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})

payload = campaign('20260914-payload-ras-off',48)
longer = campaign('20260914-capacity-stability',12)
baseline_all = campaign('20260913-capacity',36)
names = {row['cell'] for row in longer}
baseline = [row for row in baseline_all if row['cell'] in names]
require(len(names)==4 and len(baseline)==12, 'Longer/baseline cell identities differ')
pg, lg, bg = group(payload), group(longer), group(baseline)
require(len(pg)==16 and all(len(g)==3 for g in pg.values()), 'Payload groups incomplete')
require(len(lg)==4 and all(len(g)==3 for g in lg.values()), 'Longer groups incomplete')
matching = {}
for name in lg:
    long0, base0 = lg[name][0], bg[name][0]
    different = []
    for key in ['family','bytes','ctas','threads','producers','workers','contexts','disc',
                'requested_rc','requested_dci','requested_rings','requested_chain','reported_queues',
                'reported_producers_per_queue','reported_queue_slots','binary_hashes','gpu_ids']:
        if long0[key] != base0[key]: different.append(key)
    for row in lg[name]+bg[name]:
        reference = long0 if row['campaign'].endswith('stability') else base0
        if row['settings'] != reference['settings']: different.append('within_cohort_settings')
    for key in ('env','cpu_mask'):
        if long0['settings'][key] != base0['settings'][key]: different.append('settings.'+key)
    require(long0['iters']==10000 and long0['warmup']==1000 and
            base0['iters']==1000 and base0['warmup']==100, 'Unexpected longer/baseline iteration shape')
    matching[name] = {'configuration_differences_besides_iteration_count':sorted(set(different)),
        'environment_delta':{k:{'baseline':base0['settings']['env'].get(k),'longer':long0['settings']['env'].get(k)} for k in sorted(set(base0['settings']['env'])|set(long0['settings']['env'])) if base0['settings']['env'].get(k)!=long0['settings']['env'].get(k)},
        'system_gdrcopy':'2.5.2 installed for longer/payload campaigns; absent in historical baseline',
        'baseline_rate_median':statistics.median(r['mmsg_s'] for r in bg[name]),
        'longer_rate_median':statistics.median(r['mmsg_s'] for r in lg[name]),
        'rate_ratio_longer_over_baseline':statistics.median(r['mmsg_s'] for r in lg[name])/
                                          statistics.median(r['mmsg_s'] for r in bg[name])}

for name, rows in [('payload-runs.csv',payload),('stability-runs.csv',longer),('baseline-runs.csv',baseline)]:
    csv_write(name, rows)
findings = {'payload':payload,'longer_capacity':longer,'baseline':baseline,'cohort_comparison':matching,
            'valid_payload':sum(r['valid'] for r in payload),'valid_longer':sum(r['valid'] for r in longer),
            'input_sha256':INPUTS,'review_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'findings.json').write_text(json.dumps(findings,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in findings.items() if k in ['valid_payload','valid_longer','cohort_comparison']},indent=2))
