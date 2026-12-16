"""Download actual public historical incident leads; sample whole case memberships."""
import argparse, json, random, os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from traceguard.config import *
from traceguard.data import *

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cases',type=int,default=1200); p.add_argument('--revision',default=None); p.add_argument('--local-file'); p.add_argument('--force',action='store_true'); p.add_argument('--skip-embeddings',action='store_true'); a=p.parse_args()
    if a.cases < 1: p.error('--cases must be positive')
    manifest_path=PROCESSED/'manifest.json'; record_path=PROCESSED/'records.jsonl'
    if manifest_path.exists() and record_path.exists() and not a.force and not a.local_file and not a.revision:
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['requested_cases']==a.cases and old['corpus_sha256']==file_hash(record_path):
            print('Using existing prepared corpus. Use --force to rebuild.')
            if not a.skip_embeddings:
                from traceguard.retrieval import Engine
                Engine(load_dense=True)
            return
    if a.local_file:
        source=Path(a.local_file); revision='local-file'
    else:
        revision=HfApi().dataset_info(REPO,revision=a.revision or 'main').sha
        print('Dataset revision:',revision,flush=True)
        source=Path(hf_hub_download(REPO,SOURCE,repo_type='dataset',revision=revision,cache_dir=CACHE/'hf'))
    required=['artifact_id','org_id','incident_ids','timestamp','event_time',*FIELDS]
    frame=pd.read_parquet(source,columns=required)
    records=[]; seen=set(); cases=defaultdict(list)
    for row in frame.to_dict('records'):
        rid=clean(row['artifact_id']); org=clean(row['org_id']); inc=memberships(row['incident_ids'])
        try: ts=float(row['timestamp'])
        except (ValueError,TypeError): continue
        if not rid or not org or not inc or not np.isfinite(ts) or not 0 < ts < 4102444800 or rid in seen: continue
        seen.add(rid)
        try: et=float(row['event_time']); et=et if np.isfinite(et) and 0 < et < 4102444800 else None
        except (ValueError,TypeError): et=None
        r={'id':rid,'org_id':org,'incidents':inc,'timestamp':ts,'event_time':et,**{k:clean(row[k]) for k in FIELDS}}
        for c in inc: cases[(org,c)].append(len(records))
        records.append(r)
    if not cases: raise RuntimeError('No valid incident records found. Check the source schema.')
    # Favor cases with enough records for multi-evidence investigation; cap giant cases only by selection, not truncation.
    eligible=sorted(c for c,ii in cases.items() if 2<=len(ii)<=100)
    if not eligible: raise RuntimeError('No cases with 2–100 records in input.')
    rng=random.Random(SEED); chosen=sorted(rng.sample(eligible,min(a.cases,len(eligible))))
    inds=sorted({i for c in chosen for i in cases[c]}); selected=[records[i] for i in inds]
    selected.sort(key=lambda r:(r['org_id'],r['timestamp'],r['id']))
    tmp=record_path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        for r in selected: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(record_path)
    manifest={'dataset':REPO,'revision':revision,'source':SOURCE,'source_sha256':file_hash(source),'corpus_sha256':file_hash(record_path),'requested_cases':a.cases,'selected_cases':[list(c) for c in chosen],'records':len(selected),'source_rows':len(frame),'org_counts':dict(Counter(r['org_id'] for r in selected)),'seed':SEED,'embedding_model':EMBED_MODEL,'scope':'historical incident leads only; retrospective incident membership; no reports or labels indexed'}
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Prepared {len(selected):,} records from {len(chosen):,} selected cases.',flush=True)
    if not a.skip_embeddings:
        from traceguard.retrieval import Engine
        Engine(load_dense=True)
    print('Preparation complete.')
if __name__=='__main__': main()
