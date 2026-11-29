"""Download only the rows of one model from a range of row groups (selected columns), one small parquet per row group.
Usage: python sim/fetch_model_rgs.py FIRST LAST [MODEL] [OUTDIR]"""
import sys, os, pandas as pd, pyarrow.parquet as pq, fsspec
from concurrent.futures import ThreadPoolExecutor
URL = "https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
first, last = int(sys.argv[1]), int(sys.argv[2]); MODEL = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen2.5-72B-Instruct"
OUTDIR = sys.argv[4] if len(sys.argv) > 4 else "dl/q24"; os.makedirs(OUTDIR, exist_ok=True)
names = pd.read_csv("dl/chute_models.csv"); ids = set(names[names.name == MODEL].chute_id)
COLS = ["chute_id", "user_id", "instance_id", "started_at", "completed_at", "it", "ot", "ttft"]
def get(rg):
    out = f"{OUTDIR}/rg{rg}.parquet"
    if os.path.exists(out): return rg, -1
    with fsspec.open(URL, mode="rb", block_size=8*1024*1024, cache_type="readahead").open() as fh:
        df = pq.ParquetFile(fh).read_row_group(rg, columns=COLS).to_pandas()
    q = df[df.chute_id.isin(ids)]; q.to_parquet(out); return rg, len(q)
with ThreadPoolExecutor(8) as ex:
    for rg, n in ex.map(get, range(first, last + 1)): print("rg", rg, "rows", n, flush=True)
