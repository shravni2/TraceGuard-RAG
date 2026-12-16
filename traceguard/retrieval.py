"""BM25, dense and constrained retrieval over a fixed case corpus."""
import json, re, time
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from .config import *
from .data import *

METHODS=('bm25','dense','hybrid','metadata','temporal','provenance','traceguard')
TOKEN=re.compile(r'[\w.:-]+',re.UNICODE)
def tokens(s): return TOKEN.findall(s.lower())
def top(scores, candidates, n):
    return sorted(candidates,key=lambda i:(-float(scores[i]),int(i)))[:n]

class Engine:
    def __init__(self, records=None, load_dense=True):
        self.records=read_corpus() if records is None else records
        if not self.records: raise ValueError('Empty evidence corpus')
        self.cases=case_map(self.records); self.by_id={r['id']:i for i,r in enumerate(self.records)}
        self.orgs=defaultdict(list)
        for i,r in enumerate(self.records): self.orgs[r['org_id']].append(i)
        self.texts=[record_text(r) for r in self.records]
        self.entity_sets=[entities(r) for r in self.records]
        self.vec=CountVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,dtype=np.float32)
        self.counts=self.vec.fit_transform(self.texts).tocsr()
        lengths=np.asarray(self.counts.sum(axis=1)).ravel(); avg=max(float(lengths.mean()),1)
        df=np.asarray((self.counts>0).sum(axis=0)).ravel(); self.idf=np.log(1+(len(lengths)-df+.5)/(df+.5))
        norm=1.2*(.25+.75*lengths/avg)
        matrix=self.counts.copy(); rowidx=np.repeat(np.arange(matrix.shape[0]),np.diff(matrix.indptr)); matrix.data=matrix.data*2.2/(matrix.data+norm[rowidx]); self.bm25=matrix.multiply(self.idf).tocsr()
        self.model=None; self.emb=None; self.query_cache={}
        if load_dense: self.load_dense(cache=records is None)
    def load_dense(self,cache=True):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(EMBED_MODEL,device='cpu',cache_folder=str(CACHE/'models'),trust_remote_code=False)
        path=PROCESSED/'embeddings.npy'; meta=PROCESSED/'embeddings.json'; key={'corpus':file_hash(PROCESSED/'records.jsonl') if cache else '', 'model':EMBED_MODEL}
        if cache and path.exists() and meta.exists() and json.loads(meta.read_text())==key:
            arr=np.load(path,allow_pickle=False)
            if arr.shape==(len(self.records),384): self.emb=arr; return
        self.emb=np.asarray(self.model.encode(self.texts,batch_size=32,normalize_embeddings=True,show_progress_bar=True),dtype=np.float32)
        if cache:
            np.save(path,self.emb); meta.write_text(json.dumps(key))
    def scores(self,q,need_dense):
        key=(q,need_dense)
        if key in self.query_cache:return self.query_cache[key]
        sparse=np.asarray((self.bm25 @ self.vec.transform([q]).sign().T).toarray()).ravel()
        dense=None
        if need_dense:
            if self.emb is None: raise RuntimeError('Dense index unavailable. Run prepare without --skip-embeddings.')
            v=self.model.encode('Represent this sentence for searching relevant passages: '+q,normalize_embeddings=True)
            dense=self.emb @ v
        if len(self.query_cache)>=128:self.query_cache.clear()
        self.query_cache[key]=(sparse,dense);return sparse,dense
    def retrieve(self,q,org,case,cutoff,method='traceguard',k=8,allowed=None):
        if method not in METHODS: raise ValueError(method)
        if not np.isfinite(cutoff) or k<1: raise ValueError('Invalid cutoff or k')
        t=time.perf_counter(); pool=list(self.orgs.get(org,[])); allowed=set(allowed) if allowed is not None else None
        if allowed is not None:pool=[i for i in pool if self.records[i]['id'] in allowed]
        case_indices=set(self.cases.get((org,case),[]))
        valid=[i for i in pool if self.records[i]['timestamp']<=cutoff]
        case_valid=[i for i in valid if i in case_indices]
        if method in ('metadata','provenance','traceguard'): candidates=case_valid
        elif method=='temporal': candidates=valid
        else: candidates=pool
        s,d=self.scores(q,method in ('dense','hybrid','temporal','provenance','traceguard'))
        fused=np.zeros(len(self.records),dtype=np.float32)
        if method in ('hybrid','temporal','provenance','traceguard'):
            for arr in (s,d):
                for rank,i in enumerate(top(arr,candidates,len(candidates)),1): fused[i]+=1/(60+rank)
            score=fused.copy()
        elif method=='dense':score=d
        else:score=s.copy()
        # Entity graph uses only admissible evidence; anchors are explicit in the question or top initial evidence.
        if method in ('provenance','traceguard') and candidates:
            qlow=q.lower(); explicit={e for i in candidates for e in self.entity_sets[i] if len(e)>=3 and re.search(r'(?<![\w-])'+re.escape(e.lower())+r'(?![\w-])',qlow)}
            seeds=explicit or set().union(*(self.entity_sets[i] for i in top(score,candidates,min(2,len(candidates)))))
            if seeds:
                for i in candidates:
                    overlap=len(seeds & self.entity_sets[i])/len(seeds | self.entity_sets[i]);score[i]+=.008*overlap
        chosen=top(score,candidates,k)
        return {'records':[self.records[i] for i in chosen],'scores':[float(score[i]) for i in chosen], 'method':method,'pool':len(pool),'admissible':len(case_valid),'after_cutoff':len(pool)-len(valid),'outside_case':len(valid)-len(case_valid),'latency_ms':(time.perf_counter()-t)*1000}
