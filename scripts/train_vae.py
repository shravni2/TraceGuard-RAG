"""Train the VAE on existing TraceGuard records. No downloads or demo corpus."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from traceguard.config import PROCESSED,RESULTS
from traceguard.data import read_corpus,file_hash
from traceguard.vae import VAE, eligible_split,fit_vocab,encode,feature_names

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=25);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if not 1<=a.epochs<=200 or not 0<=a.seed<2**32:p.error("epochs: 1-200; seed: 0-4294967295")
    records=read_corpus()
    corpus_hash=file_hash(PROCESSED/"records.jsonl")
    split=eligible_split(records,a.seed)
    train_records=[r for r,s in zip(records,split) if s=="train"]
    vocab=fit_vocab(train_records)
    x=encode(records,vocab); names=feature_names(vocab)
    if min(np.sum(split==s) for s in ("train","calibration","test"))<2:
        raise RuntimeError("Not enough records in each split.")
    model=VAE(x.shape[1],hidden=32,latent=4,seed=a.seed)
    t=time.perf_counter()
    history=model.train(x[split=="train"],epochs=a.epochs)
    score=model.scores(x)
    threshold=float(np.quantile(score[split=="calibration"],.95))
    frame=pd.DataFrame({"id":[r["id"] for r in records],"org_id":[r["org_id"] for r in records],
                        "split":split,"score":score,"flagged":score>threshold})
    folder=RESULTS/"vae";folder.mkdir(parents=True,exist_ok=True)
    model.save(folder/"weights.npz")
    pd.DataFrame(history).to_csv(folder/"training.csv",index=False)
    frame.to_csv(folder/"scores.csv",index=False)
    meta={"schema":1,"corpus_sha256":corpus_hash,"input_dim":x.shape[1],"hidden":model.hidden,"latent":model.latent,
          "epochs":a.epochs,"seed":a.seed,"beta":.15,"learning_rate":.003,"batch_size":64,"vocab":vocab,"feature_names":names,
          "threshold":threshold,"threshold_rule":"95th percentile of calibration reconstruction MSE",
          "split_counts":{}, "training_seconds":time.perf_counter()-t,
          "note":"Retrospective unsupervised novelty scoring; flagged does not mean malicious. Shared-case records excluded from fitting/calibration/test, scored only for exploration. No ground-truth accuracy computed."}
    for s in ("train","calibration","test","excluded-shared"):
        mask=split==s
        meta["split_counts"][s]={"records":int(mask.sum()),"mean_error":float(score[mask].mean()) if mask.any() else None,
                                  "flagged":int(np.sum(score[mask]>threshold))}
    meta["weights_sha256"]=file_hash(folder/"weights.npz")
    (folder/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("VAE training completed.")
    print("Input features:",len(names),"| latent dimensions:",model.latent)
    print("Initial / final objective:",round(history[0]["loss"],5),"/",round(history[-1]["loss"],5))
    print("Calibration threshold:",round(threshold,6))
    for k,v in meta["split_counts"].items():print(k,v)
    print("Saved:",folder)
    print("Restart Streamlit. VAE scores appear directly in Investigate.")
if __name__=="__main__":main()
