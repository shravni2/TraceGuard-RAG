"""Small CPU-only variational autoencoder for security-record feature profiles.

No identifiers, incident labels, external APIs or raw synthetic logs are used.
This is an exploratory novelty model, not a trained attack classifier.
"""
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np

CAT_FIELDS = ("message_type", "action", "severity", "stream_name")
PRESENCE = ("username", "src_host", "dst_host", "src_ip", "dst_ip", "vendor_code")
NUM_NAMES = ["present:" + f for f in PRESENCE] + ["message_length", "hour_sin", "hour_cos"]

def eligible_split(records, seed=42):
    """Keep single-membership cases together. Exclude shared memberships."""
    groups = sorted({(str(r["org_id"]), str(r["incidents"][0])) for r in records
                     if len(r.get("incidents", [])) == 1})
    if len(groups) < 5:
        raise ValueError("At least five single-membership cases are needed.")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    ncal = max(1, int(len(groups)*.15))
    ntest = max(1, int(len(groups)*.15))
    mapping = {g: ("calibration" if i < ncal else "test" if i < ncal+ntest else "train")
               for i,g in enumerate(groups)}
    split = [mapping[(str(r["org_id"]), str(r["incidents"][0]))]
             if len(r.get("incidents", [])) == 1 else "excluded-shared" for r in records]
    return np.asarray(split)

def fit_vocab(records, max_categories=16):
    return {f: [v for v,_ in sorted(Counter(str(r.get(f) or "<missing>") for r in records).items(),
                                 key=lambda item:(-item[1], item[0]))[:max_categories]]
            for f in CAT_FIELDS}

def feature_names(vocab):
    names = list(NUM_NAMES)
    for field in CAT_FIELDS:
        names += [field + "=" + v for v in vocab[field]]
        names += [field + "=<other>"]
    return names

def encode(records, vocab):
    x = np.zeros((len(records), len(feature_names(vocab))), dtype=np.float32)
    maps = {f: {v:i for i,v in enumerate(vocab[f])} for f in CAT_FIELDS}
    for i,r in enumerate(records):
        x[i,:len(PRESENCE)] = [bool(r.get(f)) for f in PRESENCE]
        x[i,len(PRESENCE)] = min(len(str(r.get("message_sanitized") or "")),1000)/1000
        day = float(r.get("timestamp",0)) % 86400
        phase = day/86400*2*math.pi
        x[i,len(PRESENCE)+1:len(PRESENCE)+3] = [(1+math.sin(phase))/2,(1+math.cos(phase))/2]
        offset = len(NUM_NAMES)
        for f in CAT_FIELDS:
            v = str(r.get(f) or "<missing>")
            x[i,offset+maps[f].get(v, len(vocab[f]))] = 1
            offset += len(vocab[f])+1
    return x

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))

class VAE:
    """Encoder -> mean/log variance -> random latent z -> decoder.

    Uses NumPy gradient calculations and Adam. Training objective:
    mean binary cross-entropy + beta * mean KL divergence to N(0,I).
    """
    def __init__(self, input_dim, hidden=32, latent=4, seed=42):
        self.input_dim, self.hidden, self.latent = input_dim,hidden,latent
        rng=np.random.default_rng(seed)
        self.rng=rng
        self.p={}
        for name,a,b in [("e",input_dim,hidden),("mu",hidden,latent),("lv",hidden,latent),
                         ("d",latent,hidden),("out",hidden,input_dim)]:
            self.p["W"+name]=(rng.normal(size=(a,b))*np.sqrt(2/(a+b))).astype(np.float32)
            self.p["b"+name]=np.zeros(b,dtype=np.float32)
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.v={k:np.zeros_like(v) for k,v in self.p.items()}
        self.step=0
    def forward(self,x,eps=None):
        p=self.p
        h=np.tanh(x@p["We"]+p["be"])
        mu=h@p["Wmu"]+p["bmu"]
        raw=h@p["Wlv"]+p["blv"]
        lv=4*np.tanh(raw/4)
        std=np.exp(.5*lv)
        eps=self.rng.normal(size=mu.shape).astype(np.float32) if eps is None else eps
        z=mu+std*eps
        dh=np.tanh(z@p["Wd"]+p["bd"])
        logits=dh@p["Wout"]+p["bout"]
        out=sigmoid(logits)
        return h,mu,lv,std,eps,z,dh,logits,out
    def loss_grad(self,x,beta=.15,eps=None):
        h,mu,lv,std,eps,z,dh,logits,out=self.forward(x,eps)
        recon=float(np.mean(np.logaddexp(0,logits)-x*logits))
        kl=float(np.mean(.5*(mu**2+np.exp(lv)-lv-1)))
        p=self.p; g={}
        a=(out-x)/x.size
        g["Wout"]=dh.T@a; g["bout"]=a.sum(0)
        a=(a@p["Wout"].T)*(1-dh**2)
        g["Wd"]=z.T@a; g["bd"]=a.sum(0)
        dz=a@p["Wd"].T
        dmu=dz+beta*mu/mu.size
        dlv=(dz*.5*std*eps+beta*.5*(np.exp(lv)-1)/lv.size)*(1-(lv/4)**2)
        g["Wmu"]=h.T@dmu; g["bmu"]=dmu.sum(0)
        g["Wlv"]=h.T@dlv; g["blv"]=dlv.sum(0)
        a=(dmu@p["Wmu"].T+dlv@p["Wlv"].T)*(1-h**2)
        g["We"]=x.T@a; g["be"]=a.sum(0)
        return recon+beta*kl,recon,kl,g
    def train(self,x,epochs=25,batch=64,lr=.003,beta=.15):
        history=[]
        for epoch in range(epochs):
            totals=np.zeros(3); n=0
            order=self.rng.permutation(len(x))
            for start in range(0,len(x),batch):
                b=x[order[start:start+batch]]
                loss,recon,kl,g=self.loss_grad(b,beta)
                if not np.isfinite(loss):raise RuntimeError("Non-finite training loss")
                self.step+=1
                for k,a in g.items():
                    a=np.clip(a,-5,5)
                    self.m[k]=.9*self.m[k]+.1*a
                    self.v[k]=.999*self.v[k]+.001*a*a
                    self.p[k]-=lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)
                totals+=len(b)*np.array([loss,recon,kl]);n+=len(b)
            total,recon,kl=totals/n
            history.append({"epoch":epoch+1,"loss":float(total),"reconstruction":float(recon),"kl":float(kl)})
        return history
    def reconstruct(self,x):
        # Deterministic anomaly score: decode the posterior mean (eps=0).
        return self.forward(x,np.zeros((len(x),self.latent),dtype=np.float32))[-1]
    def scores(self,x):
        return np.mean((self.reconstruct(x)-x)**2,axis=1)
    def generate(self,n=5,seed=42):
        z=np.random.default_rng(seed).normal(size=(n,self.latent)).astype(np.float32)
        p=self.p
        return sigmoid(np.tanh(z@p["Wd"]+p["bd"])@p["Wout"]+p["bout"])
    def save(self,path):
        np.savez_compressed(path,**self.p)
    @classmethod
    def load(cls,path,meta):
        obj=cls(meta["input_dim"],meta["hidden"],meta["latent"])
        with np.load(path,allow_pickle=False) as arr:
            for k in obj.p:
                v=arr[k]
                if v.shape!=obj.p[k].shape or not np.all(np.isfinite(v)):
                    raise ValueError("Incompatible or invalid model checkpoint.")
                obj.p[k]=v
        return obj
