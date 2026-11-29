import sys, fsspec, pyarrow.parquet as pq
URL="https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
with fsspec.open(URL, mode="rb", block_size=8*1024*1024, cache_type="readahead").open() as fh:
    pf = pq.ParquetFile(fh)
    for rg in map(int, sys.argv[1:]):
        pq.write_table(pf.read_row_group(rg), f"dl/rg{rg}_full.parquet"); print("ok", rg, flush=True)
