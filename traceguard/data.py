import json, hashlib, math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .config import PROCESSED
FIELDS = ('message_type','stream_name','src_host','dst_host','username','src_ip','dst_ip','action','severity','vendor_code','message_sanitized','timestamp_source')
ENTITY_FIELDS = ('src_host','dst_host','username','src_ip','dst_ip')

def clean(x):
    if x is None: return ''
    if isinstance(x, (float, np.floating)) and not math.isfinite(x): return ''
    try:
        if pd.isna(x): return ''
    except (ValueError, TypeError): pass
    return str(x).strip()

def memberships(x):
    if isinstance(x, str):
        try: x = json.loads(x)
        except ValueError: return []
    if isinstance(x, (list, tuple, np.ndarray)):
        return sorted({str(v) for v in x if v})
    return []

def utc(t):
    return datetime.fromtimestamp(float(t), timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')

def record_text(r):
    # Do not include retrospective labels, incident IDs or report text in the retrieval document.
    return ' | '.join([f'observed: {utc(r["timestamp"])}'] + [f'{k}: {r[k]}' for k in FIELDS if k != 'timestamp_source' and r.get(k)])

def entities(r):
    return {r[k] for k in ENTITY_FIELDS if r.get(k)}

def read_corpus():
    path = PROCESSED / 'records.jsonl'
    if not path.exists(): raise FileNotFoundError('Run setup.bat or python -m scripts.prepare first.')
    with path.open(encoding='utf-8') as f: return [json.loads(s) for s in f if s.strip()]

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def case_map(records):
    d=defaultdict(list)
    for i,r in enumerate(records):
        for case in r['incidents']: d[(r['org_id'],case)].append(i)
    return d
