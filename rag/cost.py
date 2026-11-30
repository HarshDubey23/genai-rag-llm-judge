"""Monthly cost model: self-hosted LanceDB vs Pinecone (serverless and legacy pods) at 100K / 1M / 10M vectors.

Every price is a parameter below, with its source. Bytes-per-vector is MEASURED from the local index
(results/rag_eval.json must exist), not guessed.  python -m rag.cost
"""
import json
import math
from pathlib import Path

A = {
    "dim": 384,                      # all-MiniLM-L6-v2
    "queries_per_month": 100_000,    # "large but lightly queried" index
    "monthly_churn": 0.10,           # 10% of vectors re-embedded/re-written each month
    # --- Pinecone serverless, Standard plan (pinecone.io/pricing, checked 2026-11-28) ---
    "pc_storage_per_gb": 0.33, "pc_read_per_m_ru": 16.0, "pc_write_per_m_wu": 4.0,
    "pc_min_monthly": 50.0,          # Standard plan minimum spend (third-party 2026 summaries; verify)
    "pc_ru_per_query_per_gb": 1.0, "pc_ru_min": 0.25,   # docs: ~1 RU per GB of namespace, min 0.25
    "pc_wu_per_kb": 1.0,             # ~1 WU per KB written
    # --- Pinecone legacy pods ("always-on"), p1.x1 ---
    "pod_hourly": 0.096, "pod_capacity_768d": 1_000_000,  # ~1M 768-d vectors per p1.x1 pod
    "replicas": 1,
    # --- Self-hosted LanceDB on AWS us-east-1, on-demand Linux ---
    "ec2": [  # (name, $/month = hourly*730, RAM GB) smallest instance whose RAM fits the index
        ("t4g.small", 0.0168 * 730, 2), ("t4g.medium", 0.0336 * 730, 4),
        ("t4g.large", 0.0672 * 730, 8), ("r7g.large", 0.1071 * 730, 16)],
    "ebs_gp3_per_gb": 0.08, "s3_per_gb": 0.023,
    "pq_bytes_per_vector": 48,       # IVF_PQ with 48 sub-vectors (dim 384 / 8): codes held in RAM
    "ram_overhead_gb": 1.0,          # OS + API process + embedding model (MiniLM ~90 MB)
}
HOURS = 730


def self_hosted(n, bpv):
    data_gb = n * bpv / 1e9
    # <=1M: flat/brute-force over vectors in page cache needs the raw vectors in RAM;
    # >1M: IVF_PQ, so PQ codes must be hot plus a 20% page cache of the data for refine (re-ranking) reads.
    hot_gb = n * A["dim"] * 4 / 1e9 if n <= 1_000_000 else n * A["pq_bytes_per_vector"] / 1e9 + 0.2 * data_gb
    need = hot_gb * 1.3 + A["ram_overhead_gb"]
    name, compute, ram = next(e for e in A["ec2"] if e[2] >= need)
    disk = max(8, math.ceil(data_gb * 1.5)) * A["ebs_gp3_per_gb"]  # 50% headroom for compaction
    return {"instance": name, "ram_needed_gb": round(need, 2), "data_gb": round(data_gb, 2),
            "compute": round(compute, 2), "storage": round(disk, 2), "total": round(compute + disk, 2)}


def pinecone_serverless(n, bpv, qpm=None):
    gb = n * bpv / 1e9
    storage = gb * A["pc_storage_per_gb"]
    ru = (qpm or A["queries_per_month"]) * max(A["pc_ru_min"], gb * A["pc_ru_per_query_per_gb"])
    wu = n * A["monthly_churn"] * (bpv / 1000) * A["pc_wu_per_kb"]
    usage = storage + ru / 1e6 * A["pc_read_per_m_ru"] + wu / 1e6 * A["pc_write_per_m_wu"]
    return {"gb": round(gb, 2), "read_units": int(ru), "usage": round(usage, 2),
            "total": round(max(A["pc_min_monthly"], usage), 2)}


def pinecone_pods(n):
    cap = A["pod_capacity_768d"] * 768 / A["dim"]  # capacity scales roughly with vector size
    pods = max(1, math.ceil(n / cap)) * A["replicas"]
    return {"pods": pods, "total": round(pods * A["pod_hourly"] * HOURS, 2)}


def main():
    ev = json.loads(Path("results/rag_eval.json").read_text(encoding="utf-8"))
    bpv = ev["storage"]["bytes_per_vector"]
    rows = []
    for n in (100_000, 1_000_000, 10_000_000):
        sh, sv, pod = self_hosted(n, bpv), pinecone_serverless(n, bpv), pinecone_pods(n)
        sv_busy = pinecone_serverless(n, bpv, qpm=1_000_000)
        rows.append({"vectors": n, "self_hosted": sh, "pinecone_serverless": sv, "pinecone_pods": pod,
                     "pinecone_serverless_at_1M_queries": sv_busy,
                     "savings_vs_serverless": round(1 - sh["total"] / sv["total"], 3),
                     "savings_vs_pods": round(1 - sh["total"] / pod["total"], 3)})
    out = {"assumptions": {k: v for k, v in A.items() if k != "ec2"} | {"ec2_menu": A["ec2"], "bytes_per_vector_measured": bpv},
           "rows": rows}
    Path("results/cost_comparison.json").write_text(json.dumps(out, indent=2))
    md = ["| Vectors | LanceDB self-hosted ($/mo) | Pinecone serverless, 100K q/mo ($/mo) | Pinecone p1 pods ($/mo) "
          "| Pinecone serverless, 1M q/mo ($/mo) | Savings |", "|---|---|---|---|---|---|"]
    for r in rows:
        sh, sv, pod = r["self_hosted"], r["pinecone_serverless"], r["pinecone_pods"]
        md.append(f"| {r['vectors']:,} | {sh['total']:.2f} ({sh['instance']} + {sh['data_gb']} GB gp3) | "
                  f"{sv['total']:.2f} (usage {sv['usage']:.2f}, $50 min) | {pod['total']:.2f} ({pod['pods']} pod) | "
                  f"{r['pinecone_serverless_at_1M_queries']['total']:.2f} | "
                  f"{r['savings_vs_serverless']:.0%} vs serverless, {r['savings_vs_pods']:.0%} vs pods |")
    Path("results/cost_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
