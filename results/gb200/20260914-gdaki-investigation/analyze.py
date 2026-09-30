import collections,csv,hashlib,json,re,statistics,shutil,tarfile
from pathlib import Path
ROOT=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
OUT=ROOT/'results/gb200/20260914-gdaki-investigation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writecsv(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
runs=[];timelines=[];doorbells=[];stages=[];network=[];audits=[]
for phase in sorted(OUT.glob('phase*')):
    if not (phase/'completion.json').exists():continue
    cells=sorted((phase/'campaign').glob('r*/result.json'))
    eligible=json.loads((phase/'completion.json').read_text())['audit_eligible']
    assert len(cells)==eligible
    for f in cells:
        d=f.parent;r=json.loads(f.read_text());a=json.loads((d/'audit.json').read_text());c=json.loads((d/'command.json').read_text());cell=c['cell']
        assert r['valid'] and a['eligible_for_analysis'] and not a['errors']
        assert a['campaign_manifest_sha256']==sha(phase/'campaign/manifest.json')
        for n,h in a['inputs_sha256'].items():assert sha(d/n)==h,(d,n)
        row=r['rows'][0]
        count=512*cell['iters']; assert row['msgs']==count
        packet=a['observed']['rate_packet_bound']['packets'];expected=512*(cell['iters']+cell['warmup'])+176
        assert all(v==expected for v in packet.values()),(d,packet,expected)
        assert r['validation']['mismatched']==0
        for snap in a['observed']['gpu_occupancy']['snapshots']:
            assert not snap['selected_processes'] and snap['memory_used_mib']<=64
        path=str(d.relative_to(OUT));env=cell['env'];args=cell['args'];disc=int(args[args.index('--disc')+1])
        base={'phase':phase.name,'cell':cell['name'],'repeat':c['rep'],'measured_iters':cell['iters'],'warmup':cell['warmup'],'discipline':disc,'ras':int(env['NCCL_RAS_ENABLE']),'queue_state':int(env.get('GB200_DIAG_QUEUE_STATE',0))}
        run=base|{'mmsg_s':row['mmps'],'elapsed_ms':row['ms'],'sm_mhz':row['sm_mhz'],'messages':row['msgs'],'expected_process_packets':expected,'sender_tx_packets':packet['local'],'receiver_rx_packets':packet['peer'],'binary_sha256':a['observed']['expected_binary_sha256'],'source':path}
        runs.append(run)
        raw=(d/'raw.log').read_text()
        for m in re.finditer(r'\[gb200-cta\] cta=(\d+) sm=(\d+) start_ns=(\d+) loop_ns=(\d+) wait_ns=(\d+)',raw):
            timelines.append(base|dict(zip(['cta','sm','start_ns','loop_ns','wait_ns'],map(int,m.groups())))|{'source':path})
        for m in re.finditer(r'\[gb200-db-total\] attempts=(\d+) actual=(\d+) mmio_writes=(\d+)',raw):
            doorbells.append(base|dict(zip(['attempts','actual','mmio_writes'],map(int,m.groups())))|{'mmsg_s':row['mmps'],'source':path})
        for m in re.finditer(r'\[gb200-stages\] reserve_ns=(\d+) ready_ns=(\d+) lock_ns=(\d+) submit_ns=(\d+)',raw):
            stages.append(base|dict(zip(['reserve_ns','ready_ns','lock_ns','submit_ns'],map(int,m.groups())))|{'mmsg_s':row['mmps'],'source':path})
        before=json.loads((d/'before.json').read_text());after=json.loads((d/'after.json').read_text())
        for endpoint in ['local','peer']:
            b=before[endpoint]['ports']['ibp3s0:1']['counters'];e=after[endpoint]['ports']['ibp3s0:1']['counters']
            delta={k:e[k]-b[k] for k in b}
            errors={k:v for k,v in delta.items() if any(s in k for s in ['error','discard','dropped','link_downed'])}
            assert not any(errors.values()),(d,endpoint,errors)
            network.append({'phase':phase.name,'cell':cell['name'],'repeat':c['rep'],'endpoint':endpoint,**delta})
    audits.append({'phase':phase.name,'eligible':eligible,'hashes_verified':True})
groups=[]
key=lambda r:tuple(r[k] for k in ['phase','cell','measured_iters','warmup','discipline','ras','queue_state','binary_sha256'])
grouped=collections.defaultdict(list)
for r in runs:grouped[key(r)].append(r)
for _,rs in sorted(grouped.items()):
    row={k:rs[0][k] for k in ['phase','cell','measured_iters','warmup','discipline','ras','queue_state','binary_sha256']}
    v=[r['mmsg_s'] for r in rs]
    groups.append(row|{'repeats':len(v),'median_mmsg_s':statistics.median(v),'min_mmsg_s':min(v),'max_mmsg_s':max(v)})
clocks=[]
for f in sorted(OUT.glob('phase*/*-telemetry.csv')):
    rs=[]
    for r in csv.DictReader(f.open()):rs.append({k.strip():v.strip() for k,v in r.items()})
    active=[r for r in rs if float(r['utilization.gpu [%]'].split()[0])>0]
    num=lambda k:[float(r[k].split()[0]) for r in active]
    if not active:continue
    clocks.append({'phase':f.parent.name,'endpoint':f.name.split('-')[0],'total_samples':len(rs),'active_samples':len(active),'active_definition':'reported GPU utilization > 0%','sm_min_mhz':min(num('clocks.current.sm [MHz]')),'sm_max_mhz':max(num('clocks.current.sm [MHz]')),'memory_min_mhz':min(num('clocks.current.memory [MHz]')),'memory_max_mhz':max(num('clocks.current.memory [MHz]')),'max_power_w':max(num('power.draw [W]')),'power_limit_w':min(num('power.limit [W]')),'max_temperature_c':max(num('temperature.gpu')),'active_samples_with_event_flags':sum(int(r['clocks_event_reasons.active'],16)!=0 for r in active)})
for name,rows in [('runs.csv',runs),('groups.csv',groups),('cta-timeline.csv',timelines),('doorbells.csv',doorbells),('stages.csv',stages),('network-counters.csv',network),('clocks.csv',clocks)]:writecsv(name,rows)
result={'valid_diagnostic_runs':len(runs),'groups':len(groups),'three_repeat_groups':sum(g['repeats']==3 for g in groups),'single_repeat_groups':sum(g['repeats']==1 for g in groups),'phase_audits':audits,'payload_mismatches':0,'nic_error_counter_increments':0,'exact_packet_counts_verified':True,'audit_input_hashes_verified':True,'original_benchmark_sha256':'4cd8245b82c83893437a422fd23409a43dddf8c199ed7bad3fe2c1a60a5420f3'}
(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
shutil.copy2(__file__,OUT/'analyze.py')
print(json.dumps(result,indent=2))
