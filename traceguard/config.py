from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
CACHE = ROOT / '.cache'
REPO = 'witfoo/precinct6-cybersecurity'
SOURCE = 'signals/incident_signals.parquet'
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
MODEL = os.getenv('TRACEGUARD_MODEL', 'qwen2.5:3b-instruct')
OLLAMA_URL = 'http://127.0.0.1:11434'
SEED = 42
for p in (RAW, PROCESSED, RESULTS, CACHE):
    p.mkdir(parents=True, exist_ok=True)
