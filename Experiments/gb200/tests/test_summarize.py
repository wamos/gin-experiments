import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summarize import (collect,group_cells,summarize,rate_scope,SHARED_SCOPE,BACKGROUND_SCOPE,
                       UCCLEP_RATE_SCOPE,UCCLEP_UNSUPPORTED_SCOPE)

class TestSummary(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.campaign=self.root/'campaign';self.campaign.mkdir()
        (self.campaign/'manifest.json').write_text(json.dumps({'repeats':3}))
    def tearDown(self):self.temp.cleanup()
    def add(self,rep,p50=1000,args=(),valid=True,sha='a'*64,name='proxy-base-putc',dumpvalid=True,
            family='mproxy',mode='putc',transport='mproxy_T1_R1_B1',env=None):
        d=self.campaign/f'r{rep:02d}-{name}';d.mkdir()
        binary=family+'_bench'
        c=dict(name=name,family=family,mode=mode,binary=binary,
               args=list(args),env={},local=False,iters=10,warmup=1)
        cmd=dict(cell=c,rep=rep,settings={'env':env or {},'cpu_mask':'0-31'},
                 command=['/tmp/bin/'+binary,'--mode',mode,'--iters','10',*args])
        (d/'command.json').write_text(json.dumps(cmd))
        result=dict(valid=valid,exit_code=0,errors=[],extra_flags=[] if valid else ['ibrc_backend_unconfirmed'],
            metrics=dict(p50_ns=p50,p99_ns=p50+100,p999_ns=p50+200,bytes=8,transport=transport),
            sample_validity={'status':'declared_only','valid':True,'raw_verified':False,'expected_raw_count':10},
            sample_dump={'status':'passed' if dumpvalid else 'failed','valid':dumpvalid,'sample_count':10},
            validation={'status':'passed','scope':'payload'})
        (d/'result.json').write_text(json.dumps(result))
        (d/'raw.log').write_text('[gb200-rank] '+json.dumps({'rank':'0','host':'node','binary':'/tmp/bin/'+binary,'sha256':sha})+'\n')
        return d
    def add_audit(self,d,valid=True,errors=None):
        for name in ('before.json','after.json'):
            (d/name).write_text(json.dumps({'fixture':name}))
        report=dict(schema_version=1,audit_valid=valid,errors=errors or [],
                    inputs_sha256={name:hashlib.sha256((d/name).read_bytes()).hexdigest()
                                   for name in ('command.json','result.json','raw.log','before.json','after.json')})
        (d/'audit.json').write_text(json.dumps(report))
        return report
    def test_valid_audit_and_absent_audit_are_explicit(self):
        self.add_audit(self.add(1,1000));self.add(2,3000)
        cells,_=collect([self.campaign]);groups=group_cells(cells)
        self.assertEqual(len(groups),1);self.assertEqual(groups[0]['n_valid'],2)
        self.assertTrue(cells[0]['audit_present']);self.assertTrue(cells[0]['audit_valid'])
        self.assertTrue(cells[0]['audit_hashmatched']);self.assertTrue(cells[0]['audit_schema_valid'])
        self.assertEqual(json.loads(cells[0]['audit_errors']),[])
        self.assertFalse(cells[1]['audit_present']);self.assertIsNone(cells[1]['audit_valid'])
        self.assertIsNone(cells[1]['audit_hashmatched'])
    def test_invalid_audit_excludes_otherwise_valid_run(self):
        self.add_audit(self.add(1),valid=False,errors=[{'flag':'rate_packets_below_message_count'}])
        cells,_=collect([self.campaign]);self.assertFalse(cells[0]['valid'])
        self.assertFalse(cells[0]['audit_valid']);self.assertTrue(cells[0]['audit_hashmatched'])
        self.assertIn('rate_packets_below_message_count',cells[0]['audit_errors'])
        self.assertEqual(group_cells(cells),[])
    def test_stale_audit_for_each_input_excludes_run(self):
        for name in ('command.json','result.json','raw.log','before.json','after.json'):
            with self.subTest(input=name):
                d=self.add(1);self.add_audit(d)
                (d/name).write_text((d/name).read_text()+'\n')
                cells,_=collect([self.campaign]);self.assertFalse(cells[0]['valid'])
                self.assertTrue(cells[0]['audit_valid']);self.assertFalse(cells[0]['audit_hashmatched'])
                errors=json.loads(cells[0]['audit_errors'])
                self.assertTrue(any(e['flag']=='audit_input_hash_mismatch' and e['file']==name for e in errors))
                self.assertEqual(group_cells(cells),[])
                for file in d.iterdir():file.unlink()
                d.rmdir()
    def test_wrong_audit_schema_excludes_run(self):
        d=self.add(1);report=self.add_audit(d);report['schema_version']=2
        (d/'audit.json').write_text(json.dumps(report))
        cells,_=collect([self.campaign]);self.assertFalse(cells[0]['valid'])
        self.assertFalse(cells[0]['audit_schema_valid']);self.assertTrue(cells[0]['audit_hashmatched'])
        self.assertIn('audit_schema_invalid',cells[0]['audit_errors'])
    def test_passing_audit_never_rescues_original_failure(self):
        d=self.add(1,valid=False);self.add_audit(d)
        review=dict(valid=True,extra_flags=[],result_sha256=hashlib.sha256((d/'result.json').read_bytes()).hexdigest())
        (d/'validation-review.json').write_text(json.dumps(review))
        cells,_=collect([self.campaign]);self.assertFalse(cells[0]['valid'])
        self.assertTrue(cells[0]['audit_valid']);self.assertTrue(cells[0]['audit_hashmatched'])
        self.assertTrue(cells[0]['validation_review_applied']);self.assertFalse(cells[0]['original_valid'])
        self.assertEqual(group_cells(cells),[])
    def test_median_independent_runs(self):
        for r,v in enumerate((100,1000,10000),1):self.add(r,v)
        cells,_=collect([self.campaign]);groups=group_cells(cells)
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]['p50_ns_median'],1000)
        self.assertEqual(groups[0]['p50_ns_min'],100)
        self.assertEqual(groups[0]['p50_ns_max'],10000)
        self.assertEqual(groups[0]['repetition_status'],'complete')
    def test_distinct_payload_placement_context_and_build(self):
        configs=[([], 'a'*64),(['--inline','on'],'a'*64),(['--ring-loc','system-host'],'a'*64),
                 (['--contexts','2'],'a'*64),([], 'b'*64)]
        for r,(args,sha) in enumerate(configs,1):self.add(r,args=args,sha=sha)
        self.assertEqual(len(group_cells(collect([self.campaign])[0])),len(configs))
    def test_invalid_never_grouped(self):
        self.add(1,100);self.add(2,500,valid=False);self.add(3,900,dumpvalid=False)
        cells,_=collect([self.campaign]);groups=group_cells(cells)
        self.assertEqual(groups[0]['n_valid'],1)
        self.assertEqual(groups[0]['p50_ns_median'],100)
        self.assertEqual(sum(c['valid'] for c in cells),1)
    def test_matching_review_recovers_only_flag(self):
        d=self.add(1,valid=False)
        review=dict(valid=True,extra_flags=[],result_sha256=hashlib.sha256((d/'result.json').read_bytes()).hexdigest())
        (d/'validation-review.json').write_text(json.dumps(review))
        cells,_=collect([self.campaign]);self.assertTrue(cells[0]['valid'])
        self.assertFalse(cells[0]['original_valid'])
        self.assertTrue(cells[0]['validation_review_applied'])
        result=json.loads((d/'result.json').read_text());result['metrics']['p50_ns']=999
        (d/'result.json').write_text(json.dumps(result))
        cells,_=collect([self.campaign]);self.assertFalse(cells[0]['valid'])
        self.assertFalse(cells[0]['validation_review_applied'])
    def test_review_cannot_override_process_failure(self):
        d=self.add(1,valid=False)
        result=json.loads((d/'result.json').read_text());result['exit_code']=3
        (d/'result.json').write_text(json.dumps(result))
        (d/'validation-review.json').write_text(json.dumps(dict(valid=True,extra_flags=[],result_sha256=hashlib.sha256((d/'result.json').read_bytes()).hexdigest())))
        self.assertFalse(collect([self.campaign])[0][0]['valid'])
    def test_partial_live_cell(self):
        d=self.add(1);(d/'result.json').unlink()
        cells,_=collect([self.campaign])
        self.assertEqual(cells[0]['status'],'incomplete')
        self.assertEqual(group_cells(cells),[])
    def test_campaigns_stay_separate(self):
        self.add(1)
        other=self.root/'campaign2';other.mkdir()
        (other/'manifest.json').write_text(json.dumps({'repeats':1}))
        first=self.campaign;self.campaign=other;self.add(1)
        self.assertEqual(len(group_cells(collect([first,other])[0])),2)
    def test_loaded_rate_scopes_and_unloaded_probe_rate(self):
        self.assertEqual(rate_scope('mproxy','latload',{'--rings':'32','--probe-ring':'same'}),SHARED_SCOPE)
        self.assertEqual(rate_scope('mproxy','latload',{'--rings':'1','--probe-ring':'other'}),SHARED_SCOPE)
        self.assertEqual(rate_scope('mproxy','latload',{'--rings':'32','--probe-ring':'other'}),BACKGROUND_SCOPE)
        self.assertEqual(rate_scope('gin','latload',{'--contexts':'1'}),BACKGROUND_SCOPE)
        self.assertEqual(rate_scope('ibgda','latload',{}),BACKGROUND_SCOPE)
        d=self.add(1,args=['--rings','1','--probe-ring','same','--bg-ctas','0'])
        cmd=json.loads((d/'command.json').read_text());cmd['cell']['mode']='latload';cmd['command'][2]='latload'
        (d/'command.json').write_text(json.dumps(cmd))
        result=json.loads((d/'result.json').read_text());result['metrics']['bg_win_mmps']=.125;result['metrics']['bg_peer_win_mmps']=.12
        (d/'result.json').write_text(json.dumps(result))
        cells,_=collect([self.campaign]);groups=group_cells(cells)
        self.assertEqual(cells[0]['rate_scope'],SHARED_SCOPE)
        self.assertEqual(cells[0]['completed_rate_mmsg_s'],.125)
        self.assertEqual(groups[0]['completed_rate_mmsg_s_median'],.125)
        out=self.root/'summary';summarize([self.campaign],out)
        self.assertIn('shared ring, includes probes',(out/'README.md').read_text())
    def test_outputs(self):
        self.add(1)
        output=self.root/'summary';result=summarize([self.campaign],output)
        self.assertEqual(result['valid'],1)
        self.assertTrue((output/'cells.csv').exists())
        self.assertTrue((output/'groups.csv').exists())
        self.assertIn('1/3',(output/'README.md').read_text())
        self.assertIn('result.json',(output/'README.md').read_text())
    def test_ucclep_protocols_geometry_and_memory(self):
        for rep,(mode,completion) in enumerate((('issue','same_channel_quiet_outside_sample'),
                ('putc','same_channel_quiet'),('rtt','returned_data_word')) ,1):
            self.add(rep,family='ucclep',mode=mode,name='ucclep-'+mode,
                     transport='ucclep_T2_C8',args=['--dev','mlx5_0'],
                     env={'UCCL_ATOMICS_USE_HOST_MEMORY':'1','UCCL_IB_HCA':'mlx5_1'})
        cells,_=collect([self.campaign])
        expected={'issue':'same_channel_quiet_outside_sample','putc':'same_channel_quiet','rtt':'returned_data_word'}
        for cell in cells:
            self.assertTrue(cell['valid'])
            self.assertEqual(cell['completion_protocol'],expected[cell['mode']])
            self.assertEqual(cell['payload_protocol'],'pointer_descriptor')
            self.assertEqual((cell['workers'],cell['channels_per_worker'],cell['rings']),(2,8,16))
            self.assertEqual(cell['requested_atomic_memory'],'pinned_host')
            self.assertEqual(cell['nic'],'mlx5_1')
        self.assertEqual(len(group_cells(cells)),3)
    def test_ucclep_finite_rate_includes_quiet(self):
        d=self.add(1,family='ucclep',mode='msgrate',transport='ucclep_T1_C8',
                   args=['--ctas','4','--cta-threads','32'])
        result=json.loads((d/'result.json').read_text())
        result['metrics']['messages_per_second']=1250000
        result['sample_validity'].update(status='not_applicable',expected_raw_count=None)
        result.pop('sample_dump');(d/'result.json').write_text(json.dumps(result))
        cells,_=collect([self.campaign]);cell=cells[0]
        self.assertTrue(cell['valid'])
        self.assertEqual(cell['producer_threads'],'32')
        self.assertEqual(cell['completion_protocol'],'all_channel_quiet_in_timed_interval')
        self.assertEqual(cell['rate_scope'],UCCLEP_RATE_SCOPE)
        self.assertEqual(group_cells(cells)[0]['completed_rate_mmsg_s_median'],1.25)
        out=self.root/'summary';summarize([self.campaign],out)
        self.assertIn('all-channel QUIET',(out/'README.md').read_text())
    def test_ucclep_enqueue_load_never_grouped(self):
        d=self.add(1,family='ucclep',mode='latload',transport='ucclep_T8_C8')
        result=json.loads((d/'result.json').read_text())
        result['metrics'].update(bg_win_mmps=1.25,bg_peer_win_mmps=1.2)
        (d/'result.json').write_text(json.dumps(result))
        cells,_=collect([self.campaign]);cell=cells[0]
        self.assertFalse(cell['valid'])
        self.assertEqual(cell['rate_scope'],UCCLEP_UNSUPPORTED_SCOPE)
        self.assertIsNone(cell['completed_rate_mmsg_s'])
        self.assertIsNone(cell['peer_completed_rate_mmsg_s'])
        self.assertEqual(cell['reported_bg_win_mmsg_s'],1.25)
        self.assertEqual(cell['reported_peer_bg_win_mmsg_s'],1.2)
        self.assertEqual(group_cells(cells),[])

if __name__=='__main__':unittest.main()
