"""Build a paired, deterministic evidence-retrieval benchmark using real records only."""
import argparse,json,random
from collections import defaultdict
from traceguard.config import *
from traceguard.data import *

def build_queries(records,m,limit=60,eligible_cases=None,heldout_only=False):
    rng=random.Random(SEED); cmap=case_map(records)
    byorg=defaultdict(list); bytype=defaultdict(list)
    for r in records:byorg[r['org_id']].append(r);bytype[(r['org_id'],r['message_type'])].append(r)
    candidates=[]
    for org,c in m['selected_cases']:
        if eligible_cases is not None and (org,c) not in eligible_cases:continue
        rows=sorted([records[i] for i in cmap[(org,c)]],key=lambda r:r['timestamp'])
        if any(len(r['incidents'])!=1 for r in rows):continue # prevent shared-case split leakage
        counts=defaultdict(int)
        for r in rows:counts[(utc(r['timestamp']),r['message_type'],r['stream_name'])]+=1
        eligible=[r for r in rows if r['message_type'] and r['stream_name'] and (r['action'] or r['username'] or r['src_host'] or r['dst_host']) and counts[(utc(r['timestamp']),r['message_type'],r['stream_name'])]==1]
        pairs=[(x,y) for i,x in enumerate(eligible) for y in eligible[i+1:] if utc(x['timestamp'])!=utc(y['timestamp'])]
        if pairs:candidates.append((org,c,rows,rng.choice(pairs)))
    rng.shuffle(candidates); out=[]; used=0
    for org,c,rows,pair in candidates:
        if used>=limit:break
        x,y=pair;cut=max(x['timestamp'],y['timestamp']); base=[r['id'] for r in rows if r['timestamp']<=cut]
        # Same-org, other-case, semantically matched natural records, never edited or fabricated.
        cross=[]
        for target in pair:
            near=[r for r in bytype[(org,target['message_type'])] if c not in r['incidents'] and r['timestamp']<=cut]
            near.sort(key=lambda r:(r['stream_name']!=target['stream_name'],abs(r['timestamp']-target['timestamp']),r['id']))
            cross.extend(r['id'] for r in near[:5])
        future=[r for r in rows if r['timestamp']>cut]
        later=sorted([r for r in bytype[(org,y['message_type'])] if r['timestamp']>cut and c not in r['incidents']],key=lambda r:(r['stream_name']!=y['stream_name'],r['timestamp'],r['id']))
        future=list(dict.fromkeys([r['id'] for r in future[:5]+later[:5]]));cross=list(dict.fromkeys(cross))
        if not cross or not future:continue
        anchors=[]
        for r in pair:
            field=next(f for f in ('action','username','src_host','dst_host') if r[f]);anchors.append({'timestamp':utc(r['timestamp']),'message_type':r['message_type'],'stream_name':r['stream_name'],'field':field,'answer':r[field],'record_id':r['id']})
        q='For the two events observed at the following exact UTC times, report the requested recorded fields, not inferred intent: '+ '; '.join(f"{z['timestamp']} ({z['message_type']}, stream {z['stream_name']}): {z['field']}" for z in anchors)+'. Cite each record.'
        gold=[z['record_id'] for z in anchors];split='test' if heldout_only else ('dev' if used%5==0 else 'test');used+=1
        for condition,pool,answerable in [('clean',base,True),('cross_case',base+cross,True),('future',base+future,True),('missing',[i for i in base if i!=gold[1]],False),('compound',[i for i in base+cross+future if i!=gold[1]],False)]:
            out.append({'id':f'{used:04d}-{condition}','split':split,'org':org,'case':c,'cutoff':cut,'question':q,'anchors':anchors,'gold_ids':gold,'condition':condition,'allowed_ids':sorted(set(pool)),'answerable':answerable})
    return out,used

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=60);a=p.parse_args()
    records=read_corpus();m=json.loads((PROCESSED/'manifest.json').read_text());out,used=build_queries(records,m,a.cases)
    if not out:raise RuntimeError('No eligible paired cases. Increase --cases in prepare or inspect fields.')
    path=RESULTS/'benchmark.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out),encoding='utf-8');(RESULTS/'benchmark_manifest.json').write_text(json.dumps({'corpus_sha256':m['corpus_sha256'],'benchmark_sha256':file_hash(path),'cases':used,'rows':len(out),'seed':SEED,'note':'Generated record-field questions, not human-validated ground truth; shared membership cases excluded.'},indent=2));print(f'{used} disjoint cases; {len(out)} paired queries written to {path}')
if __name__=='__main__':main()
