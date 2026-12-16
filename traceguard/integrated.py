"""Shared VAE scorer and safe, bounded anomaly-aware retrieval."""
import json,time
import numpy as np
import pandas as pd
from .config import PROCESSED,RESULTS
from .data import file_hash
from .vae import VAE,encode,eligible_split,feature_names

ANOMALY_WEIGHT=.15
VAE_DIR=RESULTS/'vae'
class NoveltyIndex:
    def __init__(self,records):
        self.meta=json.loads((VAE_DIR/'manifest.json').read_text(encoding='utf-8'))
        if self.meta['corpus_sha256']!=file_hash(PROCESSED/'records.jsonl'):
            raise ValueError('VAE belongs to a different corpus. Run train_vae.bat.')
        if self.meta['weights_sha256']!=file_hash(VAE_DIR/'weights.npz'):
            raise ValueError('VAE checkpoint checksum mismatch. Retrain.')
        self.model=VAE.load(VAE_DIR/'weights.npz',self.meta)
        self.x=encode(records,self.meta['vocab'])
        self.split=eligible_split(records,self.meta['seed'])
        self.names=feature_names(self.meta['vocab'])
        self.threshold=float(self.meta['threshold'])
        if not np.isfinite(self.threshold) or self.threshold<0:raise ValueError('Invalid threshold')
        self.errors=self.model.scores(self.x)
        self.scores={r['id']:float(e) for r,e in zip(records,self.errors)}
        self.splits={r['id']:str(s) for r,s in zip(records,self.split)}
        if len(self.scores)!=len(records) or not np.isfinite(self.errors).all():raise ValueError('Invalid score or record IDs')
    def describe(self,rid):
        score=self.scores.get(rid)
        return {'reconstruction_mse':score,'flagged':None if score is None else score>self.threshold,'split':self.splits.get(rid,'unknown')}
    def top(self,rows,n=10):
        return sorted(rows,key=lambda r:(-self.scores.get(r['id'],-1),r['id']))[:n]

def blend_ranks(rows,base_scores,novelty,weight=ANOMALY_WEIGHT):
    if not 0<=weight<=1:raise ValueError('weight must be 0–1')
    if not rows:return [],[]
    # Average rank for tied scores. Preserve original relevance order for ties.
    rel=pd.Series(base_scores,dtype=float).rank(method='average',pct=True).to_numpy()
    scores=pd.Series([novelty.scores[r['id']] for r in rows],dtype=float).rank(method='average',pct=True).to_numpy()
    combined=(1-weight)*rel+weight*scores
    order=sorted(range(len(rows)),key=lambda i:(-combined[i],i))
    if weight==0:order=list(range(len(rows)))
    return [rows[i] for i in order],[float(combined[i]) for i in order]

def retrieve(engine,q,org,case,cutoff,method='metadata',k=8,allowed=None,novelty=None):
    t=time.perf_counter()
    if not method.endswith('_vae'):
        return engine.retrieve(q,org,case,cutoff,method,k,allowed)
    base=method[:-4]
    if base not in ('metadata','traceguard'):raise ValueError('VAE mode requires case/time-constrained relevance')
    if novelty is None:raise ValueError('Train VAE before anomaly-aware retrieval')
    if k<1:raise ValueError('Invalid evidence budget')
    # The base method already checks org, case and timestamp. Recheck before scoring.
    ret=engine.retrieve(q,org,case,cutoff,base,max(1,len(engine.records)),allowed)
    if any(r['org_id']!=org or case not in r['incidents'] or r['timestamp']>cutoff or (allowed is not None and r['id'] not in allowed) for r in ret['records']):
        raise RuntimeError('Inadmissible record in constrained retrieval')
    ranked,scores=blend_ranks(ret['records'],ret['scores'],novelty)
    return {**ret,'records':ranked[:k],'scores':scores[:k],'method':method,'latency_ms':(time.perf_counter()-t)*1000}
