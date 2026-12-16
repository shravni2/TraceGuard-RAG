"""Deterministic field resolver for exact-anchor benchmark questions."""
from .data import utc

def match(r,a):return utc(r['timestamp'])==a['timestamp'] and r['message_type']==a['message_type'] and r['stream_name']==a['stream_name']

def resolve(rows,anchors):
    vals=[];ids=[]
    for a in anchors:
        hits=[r for r in rows if match(r,a) and r.get(a['field'])]
        if len(hits)!=1:continue
        vals.append(hits[0][a['field']]);ids.append(hits[0]['id'])
    return vals,ids

