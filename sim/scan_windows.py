import fsspec, pyarrow.parquet as pq, pandas as pd, pyarrow.compute as pc
URL="https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
cid = pd.read_csv("dl/chute_models.csv").set_index("name").chute_id["Qwen/Qwen2.5-72B-Instruct"]
with fsspec.open(URL, mode="rb", block_size=4*1024*1024, cache_type="readahead").open() as fh:
    pf = pq.ParquetFile(fh)
    for rg in [1480,1490,1495,1498,1499,1501,1502,1505,1510,1520]:
        t = pf.read_row_group(rg, columns=["chute_id","started_at"])
        n = pc.sum(pc.equal(t["chute_id"], cid)).as_py()
        print(rg, t["started_at"][0].as_py().strftime("%m-%d %H:%M"), n, flush=True)
