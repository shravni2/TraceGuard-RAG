"""Paired bootstrap differences, resampling case groups."""
import argparse
import numpy as np
import pandas as pd
from traceguard.config import RESULTS,SEED

def main():
    p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=2000);p.add_argument('--baseline',default='hybrid');a=p.parse_args()
    df=pd.read_csv(RESULTS/'details.csv');rng=np.random.default_rng(SEED);out=[]
    for condition,g in df.groupby('condition'):
        for metric in ['recall','slot_accuracy','temporal_violation','cross_case','abstention_correct']:
            v=g.pivot_table(index='case',columns='method',values=metric,aggfunc='mean')
            if not {'traceguard',a.baseline}.issubset(v.columns):continue
            delta=(v['traceguard']-v[a.baseline]).dropna().to_numpy()
            if not len(delta):continue
            samples=rng.choice(delta,size=(a.draws,len(delta)),replace=True).mean(axis=1)
            out.append({'condition':condition,'metric':metric,'baseline':a.baseline,'cases':len(delta),'mean_difference':delta.mean(),'ci_low':np.quantile(samples,.025),'ci_high':np.quantile(samples,.975)})
    if not out:raise RuntimeError('Run hybrid and traceguard evaluation first.')
    pd.DataFrame(out).to_csv(RESULTS/'paired_ci.csv',index=False);print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':main()
