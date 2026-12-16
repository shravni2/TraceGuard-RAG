"""Conservative evidence coverage checks; not a semantic entailment model."""
import re
from .data import entities, utc

def question_gate(question, records):
    if not records:return False,'No admissible evidence was retrieved.'
    required=set(re.findall(r'\b(?:USER|HOST|IP|ORG)-\d+\b',question.upper()))
    seen={v.upper() for r in records for v in entities(r)}|{r['org_id'].upper() for r in records}
    if required-seen:return False,'Explicit entities absent from retrieved records: '+', '.join(sorted(required-seen))
    dates=set(re.findall(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ',question))
    # Only treat timestamps as record anchors if question explicitly asks about events observed at them.
    if dates and 'observed at' in question.lower():
        if dates-{utc(r['timestamp']) for r in records}:return False,'Not all explicitly requested observation times are present.'
    return True,''
