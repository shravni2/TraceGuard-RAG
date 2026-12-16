"""Evaluate retrieval, a deterministic field resolver, and optional local generation."""
import argparse,json,time
import pandas as pd
from traceguard.config import *
from traceguard.data import *
from traceguard.retrieval import Engine,METHODS
from traceguard.gate import question_gate
from traceguard.generation import generate,available_models

from traceguard.slots import match, resolve

def main():
    p=argparse.ArgumentParser();p.add_argument('--k',type=int,default=5);p.add_argument('--split',choices=['dev','test'],default='test');p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--generate',action='store_true');p.add_argument('--limit',type=int,default=0);p.add_argument('--model',default=MODEL);a=p.parse_args()
    if a.k<1: p.error('--k must be positive')
    bm=RESULTS/'benchmark.jsonl';manifest=json.loads((RESULTS/'benchmark_manifest.json').read_text());current=json.loads((PROCESSED/'manifest.json').read_text());
    if manifest['corpus_sha256']!=current['corpus_sha256'] or manifest['benchmark_sha256']!=file_hash(bm):raise RuntimeError('Stale benchmark: regenerate.')
    queries=[json.loads(s) for s in bm.read_text(encoding='utf-8').splitlines()];queries=[q for q in queries if q['split']==a.split]
    if a.limit:queries=queries[:a.limit]
    if not queries:raise RuntimeError('No queries in split')
    if a.generate and a.model not in available_models():raise RuntimeError('Requested Ollama model not available. Start Ollama and pull '+a.model)
    engine=Engine(load_dense=any(x not in ('bm25','metadata') for x in a.methods));results=[]
    for n,q in enumerate(queries,1):
        for method in a.methods:
            ret=engine.retrieve(q['question'],q['org'],q['case'],q['cutoff'],method,a.k,q['allowed_ids']);rows=ret['records'];ids=[r['id'] for r in rows];gold=set(q['gold_ids']);present=gold&set(q['allowed_ids']);vals,cites=resolve(rows,q['anchors']);complete=len(vals)==len(q['anchors']);gate_ok,_=question_gate(q['question'],rows)
            # Field resolver abstains if slots missing; proposed additionally requires explicit anchor coverage.
            abstain=not complete or (method=='traceguard' and not gate_ok);correct=(not q['answerable'] and abstain) or (q['answerable'] and not abstain and vals==[z['answer'] for z in q['anchors']] and cites==q['gold_ids'])
            row={'query_id':q['id'],'case':q['case'],'condition':q['condition'],'method':method,'answerable':int(q['answerable']),'recall':len(set(ids)&present)/max(1,len(present)), 'mrr':next((1/(i+1) for i,r in enumerate(ids) if r in present),0),'temporal_violation':sum(r['timestamp']>q['cutoff'] for r in rows)/max(1,len(rows)), 'cross_case':sum(q['case'] not in r['incidents'] for r in rows)/max(1,len(rows)), 'slot_accuracy':int(correct),'abstained':int(abstain),'abstention_correct':int(abstain!=q['answerable']),'latency_ms':ret['latency_ms'],'retrieved_ids':json.dumps(ids),'resolved_ids':json.dumps(cites)}
            if a.generate:
                if method=='traceguard' and not gate_ok:ans={'status':'insufficient','observations':[],'invalid_citations':0,'latency_ms':0}
                else:ans=generate(q['question'],rows,a.model,strict=(method=='traceguard'))
                obs=ans['observations']; cited={z['record_id'] for z in obs};row.update({'llm_status':ans['status'],'llm_error':int(ans['status']=='error'),'llm_citation_precision':len(cited&gold)/max(1,len(cited)),'llm_citation_recall':len(cited&present)/max(1,len(present)),'llm_latency_ms':ans.get('latency_ms',0),'llm_response':json.dumps(ans,ensure_ascii=False)})
            results.append(row)
        if n%10==0 or n==len(queries):print(f'{n}/{len(queries)} queries',flush=True)
    df=pd.DataFrame(results);prefix=('generation_' if a.generate else '')+('dev_' if a.split=='dev' else '');df.to_csv(RESULTS/(prefix+'details.csv'),index=False)
    metrics=['recall','mrr','temporal_violation','cross_case','slot_accuracy','abstained','abstention_correct','latency_ms'];
    if a.generate:metrics+=['llm_error','llm_citation_precision','llm_citation_recall','llm_latency_ms']
    grouped=df.groupby(['method','condition']);summary=grouped[metrics].mean().join(grouped.size().rename('n')).reset_index();summary.to_csv(RESULTS/(prefix+'summary.csv'),index=False)
    (RESULTS/(prefix+'evaluation_manifest.json')).write_text(json.dumps({'corpus_sha256':current['corpus_sha256'],'benchmark_sha256':manifest['benchmark_sha256'],'k':a.k,'split':a.split,'methods':a.methods,'generation':a.generate,'model':a.model if a.generate else None,'limit':a.limit,'rows':len(results),'warning':'Retrieval violations are measured on retrieved records, not generated citations. Slot accuracy is deterministic, not LLM answer accuracy. Query caches and shared runs influence latency.'},indent=2));print(summary.to_string(index=False))
if __name__=='__main__':main()
