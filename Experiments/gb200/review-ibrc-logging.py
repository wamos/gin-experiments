#!/usr/bin/env python3
"""Review the initial runner's case-sensitive IBRC logging false negative.

Writes a hash-bound sidecar; never edits original decisions, metrics or logs.
This narrow correction cannot clear process, payload, sample or traffic errors.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign', type=Path)
    o = p.parse_args()
    for file in sorted(o.campaign.glob('*/result.json')):
        original = file.read_bytes()
        data = json.loads(original)
        flags = data.get('extra_flags', [])
        if flags != ['ibrc_backend_unconfirmed']:
            continue
        command = json.loads((file.parent/'command.json').read_text())
        env = command['settings']['env']
        if env.get('NVSHMEM_IB_ENABLE_IBGDA') != '0' or env.get('NVSHMEM_REMOTE_TRANSPORT') != 'ibrc':
            continue
        raw_bytes = (file.parent/'raw.log').read_bytes()
        raw = raw_bytes.decode(errors='replace')
        ranks = set(re.findall(r'\[\d+,(\d+)\]<stdout>:.*Successfully initialized the transport: ibrc\b', raw, re.I))
        nic = env['NVSHMEM_HCA_LIST'].split(':')[0]
        device_ranks = set(re.findall(r'\[\d+,(\d+)\]<stderr>:.*IBRC: device used '+re.escape(nic)+r'\b', raw))
        if ranks != {'0','1'} or device_ranks != {'0','1'}:
            continue
        valid = (data.get('exit_code') == 0 and data.get('log_valid') is True
                 and not data.get('errors') and data.get('sample_dump', {}).get('valid') is True)
        review = dict(result_sha256=hashlib.sha256(original).hexdigest(),
            raw_sha256=hashlib.sha256(raw_bytes).hexdigest(), reviewed_ns=time.time_ns(),
            valid=valid, extra_flags=[], evidence={'ibrc_initialized_ranks':sorted(ranks),
            'selected_nic_ranks':sorted(device_ranks),'nic':nic},
            reason='Initial runner required uppercase IBRC plus a trailing period. The library logs lowercase ibrc without a period. Both ranks explicitly initialized IBRC on the selected NIC. All original process, log, sample, and traffic gates are retained.')
        (file.parent/'validation-review.json').write_text(json.dumps(review, indent=2))
        print(file.parent.name, 'review_valid='+str(valid))

if __name__ == '__main__': main()
