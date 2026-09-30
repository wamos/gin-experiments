import csv
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
DATA = ROOT / 'results/gb200'
sys.path.insert(0, str(ROOT / 'Experiments/gb200'))
import summarize
import paper_assets

primary = {
    '20260913-oneop-default': 81,
    '20260913-fifo': 36,
    '20260913-capacity': 36,
    '20260913-load': 135,
    '20260913-controls': 36,
    '20260913-capacity-gin-paper': 6,
    '20260913-scope': 54,
    '20260913-ordering': 42,
    '20260913-placement': 12,
    '20260913-proxy-gpuack': 9,
    '20260914-payload-ras-off': 48,
    '20260914-ucclep': 12,
}
separate = {'20260914-capacity-stability': 12, '20260914-ucclep-smoke': 1}
for name, expected in (primary | separate).items():
    campaign = DATA / name
    status_path = campaign / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else None
    audit = json.loads((campaign / 'audit.json').read_text())
    if status is not None:
        assert status['complete'] and status['completed_cells'] == expected, (name, status)
    else:
        # These two historical collectors predate status.json. Require their
        # complete saved audit, then the same per-cell hash/repeat checks below.
        assert name in {'20260913-oneop-default', '20260913-fifo'}, name
    assert audit['completed_cells_audited'] == audit['eligible_for_analysis'] == expected, (name, audit)

report = {'primary_campaigns': primary, 'separate_campaigns': separate}
for name in ['20260914-payload-ras-off', '20260914-ucclep', '20260914-capacity-stability']:
    result = summarize.summarize([DATA / name], DATA / (name + '-summary'))
    assert result['cells'] == result['valid'] == (primary | separate)[name], result
    assert result['incomplete'] == 0, result
    report[name] = result

result = summarize.summarize([DATA / n for n in primary], DATA / 'summary-complete')
assert result['cells'] == result['valid'] == 507 and result['groups'] == 169, result
assert result['incomplete'] == 0, result
groups = json.loads((DATA / 'summary-complete/groups.json').read_text())
assert all(g['n_valid'] == 3 and g['repetition_status'] == 'complete' for g in groups)
report['primary_summary'] = result
result = paper_assets.export([DATA / 'summary-complete'], DATA / 'paper-assets-complete')
assert {k: result[k] for k in ['eligible_groups', 'skipped_groups', 'oneop_rows', 'capacity_rows', 'load_rows', 'payload_rows']} == {
    'eligible_groups': 169, 'skipped_groups': 0, 'oneop_rows': 12,
    'capacity_rows': 13, 'load_rows': 45, 'payload_rows': 16}, result
assert len(result['figures']) == 8, result
report['exports'] = result
review = DATA / '20260914-final-review'
review.mkdir(exist_ok=True)
(review / 'export-verification.json').write_text(json.dumps(report, indent=2) + '\n')
for source, target in [
    ('/tmp/gb200-finish-results.py', 'run-remaining.py'),
    ('/tmp/gb200-export-final.py', 'export-final.py'),
    ('/tmp/gb200-finish-harness-tests.log', 'tests.log'),
    ('/tmp/gb200-analyze-final-payload-stability.py', 'analyze-payload-stability.py'),
]:
    shutil.copy2(source, review / target)
for path in Path('/tmp/gb200-final-payload-stability-review').iterdir():
    shutil.copy2(path, review / path.name)
print(json.dumps(report, indent=2))
