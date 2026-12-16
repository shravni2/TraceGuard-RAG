"""No demo data: pure utility checks, plus optional real-corpus integration checks."""
import json
import pytest
from traceguard.data import memberships,utc,read_corpus
from traceguard.config import PROCESSED
from traceguard.gate import question_gate

def test_memberships():
    assert memberships('[]')==[]
    assert memberships('invalid')==[]

def test_empty_gate():assert question_gate('question',[])[0] is False

def test_utc():assert utc(0)=='1970-01-01T00:00:00Z'

@pytest.mark.skipif(not (PROCESSED/'records.jsonl').exists(),reason='Prepare actual dataset first')
def test_real_corpus_constraints():
    from traceguard.retrieval import Engine
    e=Engine(load_dense=False);org,case=next(iter(e.cases));cut=min(e.records[i]['timestamp'] for i in e.cases[(org,case)])
    rows=e.retrieve('recorded event',org,case,cut,'metadata')['records'];assert rows
    assert all(r['org_id']==org and case in r['incidents'] and r['timestamp']<=cut for r in rows)
    assert not e.retrieve('recorded event',org,case,cut-1,'metadata')['records']
