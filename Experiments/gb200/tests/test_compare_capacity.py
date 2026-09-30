import copy
import csv
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'Experiments/gb200'))
import compare_capacity as c

class TestComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources=c.Sources()
        cls.pib=c.read_pib(c.ARCHIVE,cls.sources)
        cls.gb,cls.ids=c.read_gb200(c.SUMMARY,cls.sources)
    def test_actual_archived_selection_and_low_repeat(self):
        self.assertEqual(len(self.pib),24);self.assertEqual(len(self.gb),24)
        rows=c.comparison(self.pib+self.gb)
        t4=next(r for r in rows if (r['workers'],r['batch'])==(4,16))
        self.assertEqual(t4['gb200_Mmsg_s_min'],45.5792)
        self.assertEqual(t4['gb200_Mmsg_s_median'],73.1849)
        t8=next(r for r in rows if (r['workers'],r['batch'])==(8,16))
        self.assertEqual(t8['pib_Mmsg_s_median'],27.7761)
        self.assertEqual(t8['gb200_Mmsg_s_median'],139.9338)
        retry=next(r for r in self.pib if r['source_cell']=='977')
        self.assertEqual((retry['attempts'],retry['historical_flags']),(2,'RC137'))
        self.assertIn('c977_a2.err',retry['log_path'])
    def test_protocol_mismatch_rejected(self):
        args=shlex.split(self.pib[0]['command'])
        self.assertTrue(c.check_command(args,1,1))
        for extra in (['--inline','on'],['--compl','gpu'],['--worker','fifo-only'],['--local']):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):c.check_command(args+extra,1,1)
    def test_missing_or_duplicate_repetition_rejected(self):
        with self.assertRaises(ValueError):c.check_matrix(self.pib[:-1],'test')
        with self.assertRaises(ValueError):c.check_matrix(self.pib+[self.pib[0]],'test')
    def test_summary_tampering_rejected(self):
        data=json.loads((c.SUMMARY/'groups.json').read_text())
        next(r for r in data if r['cell']=='capacity-proxy-T4R32B16')['completed_rate_mmsg_s_min']=73.1849
        with tempfile.TemporaryDirectory() as name:
            path=Path(name);(path/'groups.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'summary differs'):c.read_gb200(path,c.Sources())
    def test_event_numerator_checked(self):
        with (c.ARCHIVE/'e2.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        row=next(r for r in rows if r.get('cell')=='172')
        self.assertEqual(c.check_output(row,1,1)[0],2.7935)
        with self.assertRaises(ValueError):c.check_output(dict(row,msgs='409600'),1,1)
        with self.assertRaises(ValueError):c.check_output(dict(row,mmps='20.0'),1,1)

if __name__=='__main__':unittest.main()
