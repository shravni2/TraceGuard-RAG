"""Evaluate the consolidated application. Real held-out cases, no invented attacks."""
import argparse,json,time,zipfile
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from traceguard.config import *
from traceguard.data import *
from traceguard.integrated import NoveltyIndex,retrieve,ANOMALY_WEIGHT
from traceguard.retrieval import Engine
from traceguard.gate import question_gate
from scripts.benchmark import build_queries
from traceguard.slots import resolve

OUT=RESULTS/'integrated'
def write_json(path,d):path.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def model_metrics(n):
    """Reconstruction comparison; sample quality compared with actual held-out features."""
    tr=n.x[n.split=='train']; cal=n.x[n.split=='calibration']; te=n.x[n.split=='test']
    dim=min(n.model.latent,tr.shape[0],tr.shape[1]); pca=PCA(n_components=dim,random_state=42).fit(tr)
    def pca_recon(x):return np.clip(pca.inverse_transform(pca.transform(x)),0,1)
    mean=tr.mean(axis=0)
    rows=[]
    for name,fn in [('feature_mean',lambda x:np.broadcast_to(mean,x.shape)),('pca',pca_recon),('vae',n.model.reconstruct)]:
        threshold=float(np.quantile(np.mean((cal-fn(cal))**2,axis=1),.95))
        for split,x in [('train',tr),('calibration',cal),('test',te)]:
            errors=np.mean((x-fn(x))**2,axis=1)
            rows.append({'model':name,'split':split,'records':len(x),'mean_mse':float(errors.mean()),'median_mse':float(np.median(errors)),'p95_mse':float(np.quantile(errors,.95)),'threshold':threshold,'flagged':int((errors>threshold).sum()),'flag_rate':float((errors>threshold).mean())})
    recon=pd.DataFrame(rows);recon.to_csv(OUT/'reconstruction.csv',index=False)
    # Equal sample count; sample reference and test deterministically. PCA Gaussian baseline.
    # Metrics compare continuous feature profiles and are descriptive, not attack labels.
    rng=np.random.default_rng(42); count=min(1000,len(te))
    target=te[rng.choice(len(te),count,replace=False)]
    ref=tr[rng.choice(len(tr),min(2000,len(tr)),replace=False)]
    pca_sample=np.clip(pca.inverse_transform(rng.normal(size=(count,dim))*np.sqrt(pca.explained_variance_)),0,1)
    vae_sample=n.model.generate(count,seed=42)
    # Train bootstrap is an empirical reference (not a generative novelty claim).
    bootstrap=tr[rng.choice(len(tr),count,replace=True)]
    def summarize(name,x):
        dist=pairwise_distances(x.astype(np.float64),ref.astype(np.float64),metric='euclidean')/np.sqrt(x.shape[1])
        # A real record has one category per categorical group; soft profiles are not events.
        groups=[]
        for field in ('message_type','action','severity','stream_name'):
            indices=[i for i,v in enumerate(n.names) if v.startswith(field+'=')]
            if indices:groups.append(np.abs(x[:,indices].sum(axis=1)-1).mean())
        hour_indices=[n.names.index('hour_sin'),n.names.index('hour_cos')]
        circle=np.abs(np.sum((2*x[:,hour_indices]-1)**2,axis=1)-1).mean()
        return {'generator':name,'profiles':len(x),'category_mass_mae':float(np.mean(groups)),'hour_circle_mae':float(circle),'feature_mean_mae':float(np.abs(x.mean(0)-target.mean(0)).mean()),'feature_std_mae':float(np.abs(x.std(0)-target.std(0)).mean()),'covariance_mae':float(np.abs(np.cov(x,rowvar=False)-np.cov(target,rowvar=False)).mean()),'nearest_train_rmse':float(dist.min(axis=1).mean()),'near_duplicate_rate':float((dist.min(axis=1)<1e-5).mean())}
    gen=pd.DataFrame([summarize('train_bootstrap_reference',bootstrap),summarize('pca_gaussian',pca_sample),summarize('vae_prior',vae_sample),summarize('real_heldout_reference',target)])
    gen.to_csv(OUT/'generation_profiles.csv',index=False)
    print('\nRECONSTRUCTION (real held-out records)\n'+recon.to_string(index=False),flush=True)
    print('\nPROFILE DISTRIBUTION (lower moment gaps = closer; nearest distance is descriptive)\n'+gen.to_string(index=False),flush=True)

def metrics(q,ret,novelty):
    rows=ret['records'];ids=[r['id'] for r in rows];present=set(q['gold_ids'])&set(q['allowed_ids'])
    vals,cites=resolve(rows,q['anchors']);ok,_=question_gate(q['question'],rows)
    abstain=not ok or len(vals)!=len(q['anchors'])
    exact=(not q['answerable'] and abstain) or (q['answerable'] and not abstain and vals==[a['answer'] for a in q['anchors']] and cites==q['gold_ids'])
    return {'recall':len(set(ids)&present)/max(1,len(present)),'mrr':next((1/(i+1) for i,r in enumerate(ids) if r in present),0),'slot_accuracy':int(exact),'abstention_correct':int(abstain!=q['answerable']),'temporal_violation':sum(r['timestamp']>q['cutoff'] for r in rows)/max(1,len(rows)),'cross_case':sum(r['org_id']!=q['org'] or q['case'] not in r['incidents'] for r in rows)/max(1,len(rows)),'flag_fraction':sum(novelty.scores[r['id']]>novelty.threshold for r in rows)/max(1,len(rows)),'mean_reconstruction_mse':sum(novelty.scores[r['id']] for r in rows)/max(1,len(rows)),'latency_ms':ret['latency_ms']}

def llm_metrics(q,ans):
    # A strict literal proxy using verified citations AND the requested field/value.
    # Does not assess entailment or human-rated correctness.
    obs=ans['observations']; ids={o['record_id'] for o in obs}
    gold=set(q['gold_ids'])&set(q['allowed_ids'])
    hits=0
    for a in q['anchors']:
        if any(o['record_id']==a['record_id'] and (a['field']+': '+a['answer']) in o['quote'] and a['answer'].casefold() in o['statement'].casefold() for o in obs):hits+=1
    supported=ans['status']=='supported'; error=ans['status']=='error'
    return {'citation_precision':len(ids&gold)/max(1,len(ids)),'citation_recall':len(ids&gold)/max(1,len(gold)),'literal_slot_coverage':hits/len(q['anchors']),'literal_complete_or_correct_abstention':int((q['answerable'] and supported and hits==len(q['anchors'])) or (not q['answerable'] and ans['status']=='insufficient')),'error':int(error),'latency_ms':ans['latency_ms']}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--k',type=int,default=5);p.add_argument('--cases',type=int,default=60)
    p.add_argument('--dense',action='store_true',help='also compare original TraceGuard hybrid ranking')
    p.add_argument('--generate-cases',type=int,default=0,help='paired generation pilot; 5 conditions x 2 methods per case')
    p.add_argument('--model',default=MODEL)
    a=p.parse_args()
    if a.k<1 or a.cases<1 or a.generate_cases<0:p.error('Invalid limits')
    # Do not mark a partially overwritten evaluation as complete.
    OUT.mkdir(parents=True,exist_ok=True)
    if a.generate_cases:
        from traceguard.generation import generate,available_models
        if a.model not in available_models():raise RuntimeError('Start Ollama and check model name: '+a.model)
    if (OUT/'manifest.json').exists():(OUT/'manifest.json').unlink()
    records=read_corpus();m=json.loads((PROCESSED/'manifest.json').read_text(encoding='utf-8')); novelty=NoveltyIndex(records)
    if m['corpus_sha256']!=novelty.meta['corpus_sha256']:raise RuntimeError('Corpus manifest mismatch')
    model_metrics(novelty)
    eligible={(r['org_id'],r['incidents'][0]) for r,s in zip(records,novelty.split) if s=='test'}
    queries,ncases=build_queries(records,m,a.cases,eligible_cases=eligible,heldout_only=True)
    if not queries:raise RuntimeError('No eligible held-out case questions; expand real prepared corpus before rerunning.')
    for q in queries:
        assert (q['org'],q['case']) in eligible
        assert all(novelty.splits[i]=='test' for i in q['gold_ids'])
    bm=OUT/'benchmark.jsonl';bm.write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in queries),encoding='utf-8')
    methods=['metadata','metadata_vae']+(['traceguard','traceguard_vae'] if a.dense else [])
    engine=Engine(load_dense=a.dense); results=[];llm=[]
    print(f'\n{ncases} VAE-held-out cases, {len(queries)} paired questions, {len(methods)} methods',flush=True)
    for i,q in enumerate(queries,1):
        for method in methods:
            ret=retrieve(engine,q['question'],q['org'],q['case'],q['cutoff'],method,a.k,q['allowed_ids'],novelty)
            met=metrics(q,ret,novelty)
            assert met['temporal_violation']==0 and met['cross_case']==0
            common={'query_id':q['id'],'org':q['org'],'case':q['case'],'condition':q['condition'],'method':method,'answerable':q['answerable']}
            results.append({**common,**met,'retrieved_ids':json.dumps([r['id'] for r in ret['records']])})
            if a.generate_cases and (i-1)//5<a.generate_cases and method in ('metadata','metadata_vae'):
                gate,_=question_gate(q['question'],ret['records'])
                if not gate:ans={'status':'insufficient','observations':[],'latency_ms':0}
                else:ans=generate(q['question'],ret['records'],a.model,strict=True)
                llm.append({**common,**llm_metrics(q,ans),'response':json.dumps(ans,ensure_ascii=False)})
        if i%10==0 or i==len(queries):print(f'{i}/{len(queries)} queries',flush=True)
    df=pd.DataFrame(results);df.to_csv(OUT/'retrieval_details.csv',index=False)
    cols=list(metrics(queries[0],{'records':[],'latency_ms':0},novelty))
    summary=df.groupby(['method','condition'])[cols].mean().join(df.groupby(['method','condition']).size().rename('n')).reset_index()
    summary.to_csv(OUT/'retrieval_summary.csv',index=False)
    print('\nPAIRED RETRIEVAL (held-out cases)\n'+summary.to_string(index=False),flush=True)
    # Paired bootstrap across independent case groups; no resampling individual related conditions.
    rng=np.random.default_rng(42); comparisons=[]
    for base in ('metadata','traceguard'):
        if base not in methods:continue
        for condition in sorted(df.condition.unique()):
            sub=df[df.condition==condition]
            for metric in ('recall','mrr','slot_accuracy','abstention_correct','flag_fraction','mean_reconstruction_mse'):
                wide=sub.pivot(index=['org','case'],columns='method',values=metric)
                delta=(wide[base+'_vae']-wide[base]).to_numpy()
                boot=delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(1)
                comparisons.append({'base':base,'condition':condition,'metric':metric,'cases':len(delta),'delta_vae_minus_base':float(delta.mean()),'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975))})
    pd.DataFrame(comparisons).to_csv(OUT/'paired_ci.csv',index=False)
    if llm:
        ll=pd.DataFrame(llm);ll.to_csv(OUT/'llm_details.csv',index=False)
        lg=ll.groupby(['method','condition']);ls=lg[list(llm_metrics(q,{'observations':[],'status':'insufficient','latency_ms':0}))].mean().join(lg.size().rename('n')).reset_index()
        ls.to_csv(OUT/'llm_summary.csv',index=False);print('\nLOCAL LLM PILOT\n'+ls.to_string(index=False),flush=True)
    write_json(OUT/'manifest.json',{'corpus_sha256':m['corpus_sha256'],'vae_weights_sha256':novelty.meta['weights_sha256'],'benchmark_sha256':file_hash(bm),'cases':ncases,'queries':len(queries),'k':a.k,'methods':methods,'anomaly_weight':ANOMALY_WEIGHT,'llm_cases':min(ncases,a.generate_cases),'llm_rows':len(llm),'model':a.model if llm else None,'note':'Retrospective case-disjoint VAE test; flag fraction is model-defined exposure, not attack recall. No ground-truth attack labels; profile distribution comparisons are descriptive. Original benchmark untouched. LLM literal coverage is a proxy, not semantic truth.'})
    share=['manifest.json','reconstruction.csv','generation_profiles.csv','retrieval_summary.csv','paired_ci.csv']
    if llm:share.append('llm_summary.csv')
    with zipfile.ZipFile(OUT/'share_summary.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in share:z.write(OUT/name,arcname=name)
    print('Saved consolidated evaluation:',OUT,flush=True)
    print('Share results/integrated/share_summary.zip (aggregated metrics only).',flush=True)
if __name__=='__main__':main()
