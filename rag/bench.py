"""Bonus: LanceDB vs FAISS at 100K / 1M synthetic 384-d vectors (clustered like real embeddings).
Measures build time, single-query p50/p95 latency and recall@10 against exact search.  python -m rag.bench"""
import json
import tempfile
import time
from pathlib import Path

import faiss
import lancedb
import numpy as np
import pyarrow as pa

from common.metrics import percentile

DIM, NQ, K = 384, 200, 10


def data(n, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((1000, DIM)).astype(np.float32)
    x = centers[rng.integers(0, 1000, n)] + 0.6 * rng.standard_normal((n, DIM)).astype(np.float32)
    q = centers[rng.integers(0, 1000, NQ)] + 0.6 * rng.standard_normal((NQ, DIM)).astype(np.float32)
    faiss.normalize_L2(x)
    faiss.normalize_L2(q)
    return x, q


def timed(fn, queries):
    fn(queries[0])
    lat, res = [], []
    for qv in queries:
        t0 = time.perf_counter()
        res.append(fn(qv))
        lat.append((time.perf_counter() - t0) * 1000)
    return res, {"p50_ms": round(percentile(lat, 50), 2), "p95_ms": round(percentile(lat, 95), 2)}


def recall(res, truth):
    return round(float(np.mean([len(set(r) & set(t)) / K for r, t in zip(res, truth)])), 4)


def run(n):
    x, q = data(n)
    flat = faiss.IndexFlatIP(DIM)
    flat.add(x)
    truth = flat.search(q, K)[1].tolist()
    rows = []
    res, lat = timed(lambda v: flat.search(v[None], K)[1][0].tolist(), q)
    rows.append({"store": "FAISS", "index": "Flat (exact)", "build_s": 0.0, **lat, "recall@10": recall(res, truth)})
    t0 = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(DIM, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 80
    hnsw.add(x)
    b = time.perf_counter() - t0
    hnsw.hnsw.efSearch = 64
    res, lat = timed(lambda v: hnsw.search(v[None], K)[1][0].tolist(), q)
    rows.append({"store": "FAISS", "index": "HNSW32 ef=64", "build_s": round(b, 1), **lat, "recall@10": recall(res, truth)})
    with tempfile.TemporaryDirectory() as d:
        db = lancedb.connect(d)
        tbl = db.create_table("v", pa.table({"id": np.arange(n), "vector": pa.FixedSizeListArray.from_arrays(
            pa.array(x.reshape(-1)), DIM)}))
        search = lambda v: [r["id"] for r in tbl.search(v).metric("dot").limit(K).select(["id", "_distance"]).to_list()]  # noqa: E731
        res, lat = timed(search, q)
        rows.append({"store": "LanceDB", "index": "none (brute force)", "build_s": 0.0, **lat, "recall@10": recall(res, truth)})
        t0 = time.perf_counter()
        parts = int(np.sqrt(n))
        tbl.create_index(metric="dot", num_partitions=parts, num_sub_vectors=48)
        b = time.perf_counter() - t0
        disk = round(sum(p.stat().st_size for p in Path(d).rglob("*") if p.is_file()) / 1e6, 1)
        # nprobes alone did not move recall at 1M (0.45 at 20..200 probes): PQ ranking inside a dense cluster is
        # the limit, so the knob that matters is refine_factor (how many candidates get exact re-ranking).
        for npb, rf in ((20, 10), (20, 50), (20, 100), (50, 100)):
            search = lambda v: [r["id"] for r in tbl.search(v).metric("dot").nprobes(npb).refine_factor(rf)  # noqa: E731
                                .limit(K).select(["id", "_distance"]).to_list()]
            res, lat = timed(search, q)
            rows.append({"store": "LanceDB", "index": f"IVF_PQ p={parts} sub=48 nprobes={npb} refine={rf}",
                         "build_s": round(b, 1), **lat, "recall@10": recall(res, truth), "disk_mb": disk})
    for r in rows:
        r["vectors"] = n
        print(r, flush=True)
    return rows


if __name__ == "__main__":
    out = []
    for n in (100_000, 1_000_000):
        out += run(n)
        Path("results/bench_lancedb_vs_faiss.json").write_text(json.dumps(out, indent=2))
