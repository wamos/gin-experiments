import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'Experiments/gb200'))
import paper_assets as p
BASE=json.loads((ROOT/'results/gb200/20260913-oneop-summary/groups.json').read_text())
RATE=json.loads((ROOT/'results/gb200/20260913-capacity-summary/groups.json').read_text())

class TestPaperAssets(unittest.TestCase):
    def test_complete_and_distinct_repetitions(self):
        self.assertTrue(p.eligible(BASE[0])[0])
        for update in ({'n_valid':2},{'expected_repeats':1},{'n_invalid':1},
                       {'n_incomplete':1},{'repetition_status':'partial'}, {'reps':'[1,1,2]'}):
            with self.subTest(update=update):
                g=dict(BASE[0],**update);self.assertFalse(p.eligible(g)[0])
        self.assertTrue(p.eligible(dict(BASE[0],n_valid=2),True)[0])
    def test_metric_must_have_every_run(self):
        self.assertTrue(p.metric_complete(BASE[0],'p50_ns'))
        self.assertFalse(p.metric_complete(dict(BASE[0],p50_ns_n=2),'p50_ns'))
    def test_default_capacity_never_pools_disciplines(self):
        old=copy.deepcopy(next(g for g in RATE if p.backend(g)=='GIN Proxy'))
        new=copy.deepcopy(old);new['group_id']='default';new['campaign']='capacity-gin-paper'
        sig=json.loads(new['configuration_json']);i=sig['args'].index('--disc');sig['args'][i+1]='0'
        new['configuration_json']=json.dumps(sig)
        notes=[];selected=p.prefer_paper_capacity([old,new],notes)
        self.assertEqual([g['group_id'] for g in selected],['default']);self.assertTrue(notes)
    def test_axis_grouping_keeps_nonaxis_policy(self):
        a=copy.deepcopy(BASE[0]);a.update(cell='load-gdaki-private-bg0',mode='latload')
        sig=json.loads(a['configuration_json']);sig['args']=['--bg-ctas','0','--contexts','65','--probe-scope','thread']
        a['configuration_json']=json.dumps(sig)
        b=copy.deepcopy(a);b['cell']='load-gdaki-private-bg64';sig['args'][1]='64';b['configuration_json']=json.dumps(sig)
        self.assertEqual(p.trace_id(a,'load'),p.trace_id(b,'load'))
        sig['args'][-1]='gpu';b['configuration_json']=json.dumps(sig)
        self.assertNotEqual(p.trace_id(a,'load'),p.trace_id(b,'load'))
    def test_csv_fallback_and_stale_figures(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);summary=root/'summary';summary.mkdir();out=root/'out';out.mkdir()
            p.csv_write(summary/'groups.csv',[BASE[0]])
            p.csv_write(summary/'cells.csv',[{'status':'invalid'},{'status':'incomplete'}])
            (out/'load.png').write_bytes(b'stale')
            result=p.export([summary],out,make_plots=False)
            self.assertEqual(result['eligible_groups'],1)
            self.assertFalse((out/'load.png').exists())
            self.assertIn('invalid',(out/'README.md').read_text())
            self.assertEqual(json.loads((out/'manifest.json').read_text())['inputs'][0]['path'],str(summary/'groups.csv'))
    def test_payload_trace_varies_documented_size_policy(self):
        a=copy.deepcopy(next(g for g in RATE if p.backend(g)=='GDAKI'))
        a['cell']='payload-gdaki-private-bytes8'
        sig=json.loads(a['configuration_json'])
        sig['args']=['--mode','msgrate','--bytes','8','--ctas','16','--contexts','16',
                     '--threads','32','--disc','2','--iters','8000','--warmup','800']
        a['configuration_json']=json.dumps(sig)
        b=copy.deepcopy(a);b['cell']='payload-gdaki-private-bytes4096'
        for flag,value in (('--bytes','4096'),('--ctas','4'),('--contexts','4'),('--iters','1600'),('--warmup','160')):
            sig['args'][sig['args'].index(flag)+1]=value
        b['configuration_json']=json.dumps(sig)
        self.assertEqual(p.trace_id(a,'payload'),p.trace_id(b,'payload'))
        sig['args'][sig['args'].index('--disc')+1]='0';b['configuration_json']=json.dumps(sig)
        self.assertNotEqual(p.trace_id(a,'payload'),p.trace_id(b,'payload'))
    def test_scope_preserved_in_loaded_table(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);summary=root/'summary';summary.mkdir()
            g=copy.deepcopy(next(g for g in BASE if g['cell']=='proxy-base-rtt'))
            g.update(cell='load-proxy-shared-T1R1B1-bg0',mode='latload',bg_ctas=0,
                     rate_scope='completed_shared_ring_in_probe_window_including_probes')
            for key in ('completed_rate_mmsg_s','peer_completed_rate_mmsg_s'):
                for suffix in ('median','min','max'):g[key+'_'+suffix]=.125
                g[key+'_n']=3
            (summary/'groups.json').write_text(json.dumps([g]))
            result=p.export([summary],root/'out',make_plots=False)
            self.assertEqual(result['load_rows'],1)
            with (root/'out/load_rates.csv').open() as f:row=next(csv.DictReader(f))
            self.assertEqual(float(row['initiator_Mmsg_s']),.125)
            self.assertEqual(row['rate_scope'],'background + probe completions')
    def test_paper_gpuack_and_uccl_rows_are_included_without_merging_hostack(self):
        gpu=copy.deepcopy(next(g for g in BASE if g['cell']=='proxy-tuned-hostack-putc'))
        gpu.update(group_id='gpuack-fixture',campaign='proxy-gpuack',cell='proxy-tuned-gpuack-putc')
        host=next(g for g in BASE if g['cell']=='proxy-tuned-hostack-putc')
        selected=p.select_oneop([host,gpu],[])
        self.assertEqual(len(selected),2)
        self.assertEqual({key[1] for key,modes in selected},
                         {'mini-proxy, tuned host ack','mini-proxy, tuned GPU ack'})
        uccl=copy.deepcopy(RATE[0])
        uccl.update(group_id='uccl-rate-fixture',cell='ucclep-T1-hostatomics-msgrate',family='ucclep')
        self.assertEqual(p.prefer_paper_capacity([uccl],[]),[uccl])

    def test_conflicting_summary_snapshots_fail(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            (a/'groups.json').write_text(json.dumps([BASE[0]]))
            (b/'groups.json').write_text(json.dumps([dict(BASE[0],p50_ns_median=1)]))
            with self.assertRaises(ValueError):p.read_groups([a,b])

if __name__=='__main__':unittest.main()
