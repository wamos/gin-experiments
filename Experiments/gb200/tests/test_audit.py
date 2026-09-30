import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, tempfile, shutil, unittest, re
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'Experiments/gb200'))
import audit
MAN=json.loads((ROOT/'results/gb200/20260913-build-final/stage-manifest.json').read_text())
class AuditTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(prefix='gb200-audit-test-')
  self.cell=Path(self.tmp.name)/'cell';self.cell.mkdir()
 def tearDown(self):self.tmp.cleanup()
 def fixture(self,name,campaign='20260913-oneop-default'):
  source=ROOT/'results/gb200'/campaign/name
  for n in ('command.json','result.json','raw.log','before.json','after.json'):
   shutil.copyfile(source/n,self.cell/n)
 def change(self,name,fn):
  p=self.cell/name;v=json.loads(p.read_text());fn(v);p.write_text(json.dumps(v))
 def flags(self):return [e['flag'] for e in audit.audit_cell(self.cell,MAN)['errors']]
 def test_valid_nv(self):
  self.fixture('r01-nv-public-put_lat');self.assertEqual(self.flags(),[])
 def test_binary_mismatch(self):
  self.fixture('r01-nv-public-put_lat');p=self.cell/'raw.log';s=p.read_text();s=s.replace('3cce07d4b802ef6aba9dd784b11c052a91848b53fbecc80592a48e203d5842b6','0'*64,1);p.write_text(s)
  self.assertIn('endpoint_binary_hash_mismatch',self.flags());self.assertIn('rank_binary_hash_mismatch',self.flags())
 def test_rc_mismatch(self):
  self.fixture('r01-nv-public-put_lat');p=self.cell/'raw.log';p.write_text(p.read_text().replace('Creating 2 RC QPs','Creating 16 RC QPs',1));self.assertIn('nvshmem_queue_count_mismatch',self.flags())
 def test_missing_rank_queue(self):
  self.fixture('r01-nv-public-put_lat');p=self.cell/'raw.log';p.write_text('\n'.join(s for s in p.read_text().splitlines() if not ('[1,1]' in s and 'Creating 1 DCI QPs' in s)));self.assertIn('nvshmem_queue_record_count',self.flags())
 def test_auto_dci(self):
  self.fixture('r01-nv-public-put_lat');p=self.cell/'raw.log';s=p.read_text().replace('"NVSHMEM_IBGDA_NUM_DCI": "1"','"NVSHMEM_IBGDA_NUM_DCI": "0"').replace('Creating 1 DCI QPs (shared: 1, exclusive: 0)','Creating 153 DCI QPs (shared: 1, exclusive: 152)');p.write_text(s)
  self.change('command.json',lambda v:v['settings']['env'].update(NVSHMEM_IBGDA_NUM_DCI='0'));self.assertEqual(self.flags(),[])
 def test_one_wrong_gin_endpoint(self):
  self.fixture('r01-gdaki-inline-putc');p=self.cell/'raw.log';p.write_text(p.read_text().replace('rank 1 ginType=3','rank 1 ginType=2'));self.assertIn('gin_backend_mismatch',self.flags())
 def test_capacity_packet_shortfall(self):
  self.fixture('r01-capacity-proxy-T4R32B1','20260913-capacity')
  before=json.loads((self.cell/'before.json').read_text());original=json.loads((self.cell/'result.json').read_text());n=original['rows'][0]['msgs'];base=before['local']['ports']['ibp3s0:1']['counters']['port_xmit_packets']
  self.change('after.json',lambda v:v['local']['ports']['ibp3s0:1']['counters'].update(port_xmit_packets=base+n-1));self.assertIn('rate_packets_below_message_count',self.flags())
 def test_manifest_required(self):
  self.fixture('r01-nv-public-put_lat');r=audit.audit_cell(self.cell,[]);self.assertFalse(r['audit_valid']);self.assertIn('binary_missing_from_stage_manifest',[e['flag'] for e in r['errors']])
 def test_original_failure_never_rescued(self):
  self.fixture('r01-nv-public-put_lat');self.change('result.json',lambda v:v.update(valid=False));r=audit.audit_cell(self.cell,MAN);self.assertTrue(r['audit_valid']);self.assertFalse(r['eligible_for_analysis'])
 def test_audit_cell_does_not_mutate(self):
  self.fixture('r01-nv-public-put_lat');before={p.name:audit.sha(p) for p in self.cell.iterdir()};audit.audit_cell(self.cell,MAN);after={p.name:audit.sha(p) for p in self.cell.iterdir()};self.assertEqual(before,after)
 def uccl_fixture(self):
  self.fixture('r01-nv-public-put_lat')
  c=json.loads((self.cell/'command.json').read_text());c['cell'].update(family='ucclep',mode='putc',binary='ucclep_bench_T1');c['settings']['env'].update(UCCL_IB_HCA='ibp3s0',UCCL_ATOMICS_USE_HOST_MEMORY='1');(self.cell/'command.json').write_text(json.dumps(c))
  records=[]
  for line in (self.cell/'raw.log').read_text().splitlines():
   if '[gb200-rank] ' not in line:continue
   prefix,data=line.split('[gb200-rank] ',1);r=json.loads(data);r['binary']='/tmp/example/bin/ucclep_bench_T1';r['env']=c['settings']['env'];records.append(prefix+'[gb200-rank] '+json.dumps(r))
  for rank in (0,1):
   prefix=f'[1,{rank}]<stderr>:'
   records.extend([prefix+'[RDMA] Selected NIC ibp3s0 (index 0) for affinity rank 0, CUDA device 0, NUMA node 0',prefix+'[Proxy] Registered atomic_buffer_ptr MR: addr=0x1234, len=4096, rkey=0x1234',prefix+f'[bench] AFFINITY thread=0 cpu=0 numa=0 pe={rank} tid=1234 allowed=0'])
  (self.cell/'raw.log').write_text('\n'.join(records));return MAN+[{'relative':'bin/ucclep_bench_T1','sha256':'3cce07d4b802ef6aba9dd784b11c052a91848b53fbecc80592a48e203d5842b6'}]
 def test_uccl_expected_worker(self):
  man=self.uccl_fixture();self.assertTrue(audit.audit_cell(self.cell,man)['audit_valid'])
 def test_uccl_wrong_worker(self):
  man=self.uccl_fixture();p=self.cell/'raw.log';p.write_text(p.read_text().replace('cpu=0 numa=0','cpu=32 numa=1',1));self.assertIn('ucclep_worker_affinity_mismatch',[e['flag'] for e in audit.audit_cell(self.cell,man)['errors']])
 def test_uccl_missing_worker(self):
  man=self.uccl_fixture();p=self.cell/'raw.log';p.write_text('\n'.join(l for l in p.read_text().splitlines() if 'AFFINITY' not in l));self.assertIn('ucclep_worker_affinity_unconfirmed',[e['flag'] for e in audit.audit_cell(self.cell,man)['errors']])
 def test_larger_payload_packet_contract(self):
  self.fixture('r01-capacity-proxy-T4R32B1','20260913-capacity');self.change('result.json',lambda v:v['rows'][0].update(bytes=8192));self.assertEqual(self.flags(),[])
 def selected_gpu(self, snapshot, endpoint='peer'):
  import csv
  return next(row for row in csv.reader(snapshot[endpoint]['gpus']['stdout'].splitlines(),skipinitialspace=True) if row[0]=='0')
 def test_after_only_selected_gpu_process_rejects_uncontended_claim(self):
  self.fixture('r01-nv-public-put_lat')
  def occupy(v):
   uuid=self.selected_gpu(v)[1]
   v['peer']['processes']['stdout']=f'{uuid}, 12345, /tmp/other-job, 32\n'
  self.change('after.json',occupy)
  r=audit.audit_cell(self.cell,MAN)
  self.assertFalse(r['audit_valid']);self.assertFalse(r['eligible_for_analysis'])
  self.assertIn('gpu_occupancy_selected_process',[e['flag'] for e in r['errors']])
  occupied=[s for s in r['observed']['gpu_occupancy']['snapshots'] if s.get('selected_processes')]
  self.assertEqual([(s['phase'],s['endpoint']) for s in occupied],[('after','peer')])
  self.assertTrue(json.loads((self.cell/'result.json').read_text())['valid'])
 def test_memory_threshold_applies_without_process_record(self):
  self.fixture('r01-nv-public-put_lat')
  def memory(v, value):
   row=self.selected_gpu(v);old=', '.join(row);row[4]=str(value)
   v['peer']['gpus']['stdout']=v['peer']['gpus']['stdout'].replace(old,', '.join(row))
  self.change('after.json',lambda v:memory(v,64))
  self.assertEqual(self.flags(),[])
  self.change('after.json',lambda v:memory(v,65))
  self.assertIn('gpu_occupancy_memory_busy',self.flags())
 def test_missing_or_ambiguous_selected_gpu_record(self):
  for mode in ('missing','duplicate'):
   with self.subTest(mode=mode):
    self.fixture('r01-nv-public-put_lat')
    def change(v):
     q=v['peer']['gpus'];row=', '.join(self.selected_gpu(v))
     q['stdout']=q['stdout'].replace(row+'\n','') if mode=='missing' else q['stdout']+row+'\n'
    self.change('after.json',change)
    self.assertIn('gpu_occupancy_selected_row_invalid',self.flags())
 def test_missing_or_failed_queries_in_either_phase(self):
  for phase in ('before','after'):
   for field in ('gpus','processes'):
    for missing in (True,False):
     with self.subTest(phase=phase,field=field,missing=missing):
      self.fixture('r01-nv-public-put_lat')
      def change(v):
       if missing:del v['local'][field]
       else:v['local'][field]['rc']=1
      self.change(phase+'.json',change)
      self.assertIn('gpu_occupancy_query_failed',self.flags())
 def test_nonselected_gpu_occupation_allowed(self):
  self.fixture('r01-nv-public-put_lat')
  def occupy_other(v):
   import csv
   q=v['peer']['gpus'];rows=list(csv.reader(q['stdout'].splitlines(),skipinitialspace=True))
   row=next(r for r in rows if r[0]=='1');row[4]='50000'
   q['stdout']=''.join(', '.join(r)+'\n' for r in rows)
   v['peer']['processes']['stdout']=f'{row[1]}, 12345, /tmp/other-job, 50000\n'
  self.change('after.json',occupy_other)
  r=audit.audit_cell(self.cell,MAN);self.assertTrue(r['audit_valid'])
  self.assertTrue(all(not x.get('selected_processes') for x in r['observed']['gpu_occupancy']['snapshots']))
 def test_local_cell_only_requires_local_occupancy(self):
  self.fixture('r01-nv-public-put_lat')
  errors=[];before=json.loads((self.cell/'before.json').read_text());after=json.loads((self.cell/'after.json').read_text())
  before.pop('peer');after.pop('peer')
  obs=audit.audit_occupancy(before,after,{'CUDA_VISIBLE_DEVICES':'0'},{0},lambda flag,**kw:errors.append(flag))
  self.assertEqual(errors,[]);self.assertEqual(len(obs['snapshots']),2)
if __name__ == '__main__': unittest.main()
