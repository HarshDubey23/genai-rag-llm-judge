| Vectors | LanceDB self-hosted ($/mo) | Pinecone serverless, 100K q/mo ($/mo) | Pinecone p1 pods ($/mo) | Pinecone serverless, 1M q/mo ($/mo) | Savings |
|---|---|---|---|---|---|
| 100,000 | 12.90 (t4g.small + 0.23 GB gp3) | 50.00 (usage 0.57, $50 min) | 70.08 (1 pod) | 50.00 | 74% vs serverless, 82% vs pods |
| 1,000,000 | 25.17 (t4g.medium + 2.33 GB gp3) | 50.00 (usage 5.43, $50 min) | 70.08 (1 pod) | 50.00 | 50% vs serverless, 64% vs pods |
| 10,000,000 | 51.86 (t4g.large + 23.3 GB gp3) | 54.29 (usage 54.29, $50 min) | 350.40 (5 pod) | 389.81 | 4% vs serverless, 85% vs pods |
