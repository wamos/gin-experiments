import csv
import gzip
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from parse import parse_log, parse_sample_dump, COMMON, WINDOW

ROOT=Path(__file__).resolve().parents[3]
with (ROOT/'results/sec43/20260911T100041Z/e2.csv').open() as stream:
    ARCHIVE=list(csv.DictReader(stream))

def aggregate(prefix, extra='', mode=None):
    r=next(r for r in ARCHIVE if r['mode']==prefix)
    row=','.join(r[k] for k in COMMON+WINDOW)
    family='gin' if prefix.startswith('gin_') else 'mproxy' if prefix.startswith('mproxy_') else 'ibgda'
    bare=prefix.removeprefix('gin_').removeprefix('mproxy_').removesuffix('_pv')
    validation=f'[1,1]<stderr>:[bench] VALIDATE mode={bare} pe=1 checked=8 mismatched=0\n'
    if bare in {'rtt','latload'} and family!='ibgda':
        validation+=f'[1,0]<stderr>:[bench] VALIDATE mode={bare} pe=0 checked=1 mismatched=0\n'
    return '[1,0]<stdout>:'+row+'\n'+validation+extra, family, int(r['iters']), bare

def ucclep_archive(mode):
    """Use the actual 29 benchmark columns and saved stderr from one archive cell."""
    r=next(r for r in ARCHIVE if r['mode']=='ucclep_'+mode)
    archive=ROOT/'results/sec43/20260911T100041Z'
    attempts=sorted((archive/'cellerr').glob('c'+r['cell']+'_a*.err'))
    stderr=attempts[-1].read_text()
    tagged='\n'.join('[1,0]<stderr>:'+line for line in stderr.splitlines())
    return '[1,0]<stdout>:'+','.join(r[k] for k in COMMON+WINDOW)+'\n'+tagged,int(r['iters'])

def mgda(mode='issue'):
    with gzip.open(ROOT/'results/sec62/20260911T160124Z/minigda_lat.csv.gz','rt') as f:
        rr=csv.DictReader(f)
        lines=[next(rr) for _ in range(3)]
    rows=[]
    for r in lines:
        r['mode']=mode
        keys=list(r)[:20]
        rows.append('[1,0]<stdout>:'+','.join(r[k] for k in keys))
    if mode=='rtt':
        rows += ['[1,0]<stderr>:[mgda] RTT host=a rank=0 flag=1003 expect=1003 err=0 resp_delay_ns=0',
                 '[1,1]<stderr>:[mgda] RTT host=b rank=1 flag=1003 expect=1003 err=0 resp_delay_ns=0']
    else:
        rows+=['[1,1]<stderr>:[mgda] VALIDATE mode=issue stamp=1 slots=3 bytes=8 mismatched=0 first-qword=0xab']
    return '\n'.join(rows)

class TestParser(unittest.TestCase):
    def test_mgda_samples(self):
        out=parse_log(mgda(),'mgda','issue',3)
        self.assertTrue(out['valid'],out['errors'])
        self.assertEqual(out['sample_validity']['status'],'passed')
        self.assertEqual(out['metrics']['p50_ns'],192)
    def test_mgda_missing_sample(self):
        self.assertFalse(parse_log(mgda(),'mgda','issue',4)['valid'])
    def test_mgda_bad_counter(self):
        text=mgda('rtt')
        self.assertTrue(parse_log(text,'mgda','rtt',3)['valid'])
        self.assertFalse(parse_log(text.replace('flag=1003','flag=1002'),'mgda','rtt',3)['valid'])
        self.assertFalse(parse_log(text.splitlines()[0]+'\n'+text.splitlines()[1]+'\n'+text.splitlines()[2], 'mgda','rtt',3)['valid'])
    def test_aggregate_from_archives(self):
        for mode in ['wqecost','put_lat','gin_issue_pv','gin_putc_pv','gin_rtt','mproxy_issue','mproxy_putc','mproxy_rtt']:
            with self.subTest(mode=mode):
                text,fam,n,bare=aggregate(mode)
                out=parse_log(text,fam,bare,n)
                self.assertTrue(out['valid'],out['errors'])
                self.assertEqual(out['sample_validity']['status'],'declared_only')
                self.assertFalse(parse_log(text,fam,bare,n+1)['valid'])
    def test_error_after_row(self):
        text,fam,n,mode=aggregate('gin_putc_pv',extra='[1,1]<stderr>:[gin_bench] NCCL x.cu:100 ncclFoo -> failure\n')
        self.assertFalse(parse_log(text,fam,mode,n)['valid'])
    def test_validation_mismatch(self):
        text,fam,n,mode=aggregate('mproxy_putc')
        self.assertFalse(parse_log(text.replace('mismatched=0','mismatched=1'),fam,mode,n)['valid'])
        self.assertFalse(parse_log(text.splitlines()[0],fam,mode,n)['valid'])
    def test_empty(self):
        out=parse_log('','ibgda','put_lat',5000)
        self.assertFalse(out['valid'])
        self.assertIn('missing_rows',out['diagnostic_flags'])
    def test_bad_numeric(self):
        text,fam,n,mode=aggregate('gin_putc_pv')
        cols=text.splitlines()[0].split(',')
        cols[11]='nan'
        out=parse_log(','.join(cols)+'\n'+text.splitlines()[1],fam,mode,n)
        self.assertFalse(out['valid'])
    def test_both_loaded_endpoints_required(self):
        r=dict(next(r for r in ARCHIVE if r['mode']=='latload' and r['bg_ctas']=='1' and float(r['bg_peer_win_mmps'])>0))
        sample=','.join(r[k] for k in COMMON+WINDOW)
        validate='[1,1]<stderr>:[bench] VALIDATE mode=latload pe=1 checked=8 mismatched=0\n'
        ready0='[1,0]<stderr>:[bench] BGREADY ctas=1 settle_ms=50 t_ready_ms=1\n'
        ready1='[1,1]<stderr>:[bench] BGREADY ctas=1 settle_ms=50 t_ready_ms=1\n'
        def run(row,ready):
            return parse_log('[1,0]<stdout>:'+row+'\n'+validate+ready,'ibgda','latload',int(r['iters']))
        self.assertTrue(run(sample,ready0+ready1)['valid'])
        self.assertFalse(run(sample,ready0)['valid'])
        self.assertFalse(run(sample,ready0+ready0)['valid'])
        r['bg_peer_win_mmps']='0.0'
        self.assertFalse(run(','.join(r[k] for k in COMMON+WINDOW),ready0+ready1)['valid'])
    def test_bgready_error(self):
        text,fam,n,mode=aggregate('put_lat',extra='[1,1]<stderr>:[bench] BGREADY timeout ctas=16 started=0 after 30 s\n')
        self.assertFalse(parse_log(text,fam,mode,n)['valid'])
    def test_fifo_not_payload_validated(self):
        text,fam,n,mode=aggregate('mproxy_issue')
        text=text.splitlines()[0].replace(',8,1,1,', '_fo,8,1,1,')+'\n[mproxy] OPTS worker=fifo-only\n'
        out=parse_log(text,fam,mode,n)
        self.assertTrue(out['valid'],out['errors'])
        self.assertEqual(out['validation']['status'],'not_checked')
    def test_local_accounting(self):
        text,fam,n,mode=aggregate('mproxy_issue')
        text=text.splitlines()[0].replace(',8,1,1,', '_local_fo,8,1,1,')+'\n[mproxy] OPTS worker=fifo-only local=1\n'
        check=f'[mproxy] LOCAL_VALIDATE ring=0 expected={n+500} head={n+500} tail={n+500} consumed={n+500} completed={n+500} mismatched=0\n'
        out=parse_log(text+check,fam,mode,n)
        self.assertTrue(out['valid'],out['errors'])
        self.assertEqual(out['validation']['status'],'passed')
        self.assertEqual(out['validation']['payload_status'],'not_checked')
        self.assertFalse(parse_log(text,fam,mode,n)['valid'])
        self.assertFalse(parse_log(text+check.replace(f'head={n+500}', 'head=0'),fam,mode,n)['valid'])
        self.assertFalse(parse_log(text+check.replace('mismatched=0','mismatched=1'),fam,mode,n)['valid'])
        self.assertFalse(parse_log(text+check.strip()+' ok=0\n',fam,mode,n)['valid'])
        self.assertFalse(parse_log(text+check.replace(str(n+500),'0'),fam,mode,n)['valid'])
    def test_exempt_nv_mode(self):
        text,fam,n,_=aggregate('put_lat')
        text=text.replace('put_lat','p_lat')
        out=parse_log(text,fam,'p_lat',n)
        self.assertTrue(out['valid'],out['errors'])
        self.assertEqual(out['validation']['status'],'not_checked')
    def test_dump(self):
        self.assertTrue(parse_sample_dump('0,100\n1,200\n2,150',3)['valid'])
        self.assertTrue(parse_sample_dump('100\n200\n150',3)['valid'])
        self.assertFalse(parse_sample_dump('0,100\n0,200\n2,150',3)['valid'])
        self.assertFalse(parse_sample_dump('0,0\n1,200\n2,150',3)['valid'])
        self.assertFalse(parse_sample_dump('0,100\n1,200',3)['valid'])
    def test_duplicate_aggregate(self):
        text,fam,n,mode=aggregate('put_lat')
        self.assertFalse(parse_log(text+'\n'+text.splitlines()[0],fam,mode,n)['valid'])
    def test_truncated_csv(self):
        text,fam,n,mode=aggregate('put_lat')
        text='\n'.join([','.join(text.splitlines()[0].split(',')[:22]),text.splitlines()[1]])
        self.assertFalse(parse_log(text,fam,mode,n)['valid'])
    def test_ucclep_archived_four_modes(self):
        for mode in ('issue','putc','rtt','msgrate'):
            with self.subTest(mode=mode):
                text,n=ucclep_archive(mode)
                out=parse_log(text,'ucclep',mode,n)
                self.assertTrue(out['valid'],out['errors'])
                self.assertEqual(len(out['rows'][0]['_raw_columns']),29)
                self.assertEqual(out['validation']['status'],'passed')
                self.assertGreater(out['validation']['checked'],0)
                self.assertIn('atomic_registration_probe_fallback',out['diagnostic_flags'])
                self.assertEqual(out['sample_validity']['status'],'not_applicable' if mode=='msgrate' else 'declared_only')
                self.assertFalse(parse_log(text,'ucclep',mode,n+1)['valid'])
    def test_ucclep_rtt_requires_both_endpoints(self):
        text,n=ucclep_archive('rtt')
        missing='\n'.join(line for line in text.splitlines() if 'VALIDATE mode=rtt pe=1' not in line)
        self.assertIn('validation_endpoints_missing',parse_log(missing,'ucclep','rtt',n)['diagnostic_flags'])
        self.assertFalse(parse_log(text.replace('mismatched=0','mismatched=1'),'ucclep','rtt',n)['valid'])
        self.assertFalse(parse_log(text.replace('pe=1 checked=1','pe=1 checked=0'),'ucclep','rtt',n)['valid'])
    def test_ucclep_errors_and_probe_scope(self):
        text,n=ucclep_archive('putc')
        for error in ('[ucclep] CUDA FAIL foo.cu:100: bad',
                      'CQE ERROR wr_id=0 status=12', 'RDMA error: post failed',
                      '[RDMA] GPU payload probe failed on NIC mlx5_0 (bytes=81960, errno=14: Bad address)'):
            with self.subTest(error=error):
                self.assertFalse(parse_log(text+'\n'+error,'ucclep','putc',n)['valid'])
        other,fam,n,mode=aggregate('gin_putc_pv')
        probe='[RDMA] atomic buffer probe failed on NIC mlx5_0 (bytes=81960, errno=14: Bad address)'
        self.assertFalse(parse_log(other+probe,fam,mode,n)['valid'])
    def test_ucclep_loaded_is_unsupported(self):
        text,n=ucclep_archive('latload')
        out=parse_log(text,'ucclep','latload',n)
        self.assertFalse(out['valid'])
        self.assertIn('unsupported_mode',out['diagnostic_flags'])
    def test_ucclep_truncated_and_raw_samples(self):
        text,n=ucclep_archive('issue')
        lines=text.splitlines();lines[0]=','.join(lines[0].split(',')[:24])
        self.assertIn('column_count',parse_log('\n'.join(lines),'ucclep','issue',n)['diagnostic_flags'])
        self.assertTrue(parse_sample_dump('iter,ns\n0,100\n1,200',2,'ucclep')['valid'])
        self.assertFalse(parse_sample_dump('iter,ns\n0,100',2,'ucclep')['valid'])

if __name__=='__main__': unittest.main()
