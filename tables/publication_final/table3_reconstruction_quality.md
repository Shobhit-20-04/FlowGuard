# Table 3: 10-Seed Reconstruction MAE & RMSE (SDUM vs B2 1/p)

**Provenance:** Source: results/publication_final/final_10seed_reconstruction_raw.csv | Seeds: [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]

| mechanism | sampling_rate | method | fwd_packets_mae_mean | fwd_packets_rmse_mean | fwd_bytes_mae_mean | fwd_bytes_rmse_mean |
| --- | --- | --- | --- | --- | --- | --- |
| asymmetric | 0.1 | B2: Rescaling (1/p) | 26.1787 | 62.3537 | 2217.0086 | 3910.5032 |
| asymmetric | 0.1 | SDUM | 26.2216 | 63.4677 | 2247.4785 | 3954.7093 |
| bernoulli | 0.01 | B2: Rescaling (1/p) | 83.7038 | 208.3761 | 6730.0646 | 13188.2632 |
| bernoulli | 0.01 | SDUM | 77.3168 | 212.0772 | 5288.2039 | 11857.4297 |
| bernoulli | 0.05 | B2: Rescaling (1/p) | 38.3548 | 90.9037 | 3284.9224 | 5739.8299 |
| bernoulli | 0.05 | SDUM | 37.4903 | 92.6539 | 3089.1116 | 5660.2563 |
| bernoulli | 0.1 | B2: Rescaling (1/p) | 26.1998 | 61.8566 | 2225.2895 | 3904.8224 |
| bernoulli | 0.1 | SDUM | 26.2034 | 63.1722 | 2244.4194 | 3946.2714 |
| bernoulli | 0.2 | B2: Rescaling (1/p) | 17.7884 | 42.0432 | 1507.5897 | 2647.0165 |
| bernoulli | 0.2 | SDUM | 17.7581 | 42.691 | 1536.5397 | 2692.0905 |
| bernoulli | 1.0 | B2: Rescaling (1/p) | 0.0 | 0.0 | 0.0 | 0.0 |
| bernoulli | 1.0 | SDUM | 0.0 | 0.0 | 0.0 | 0.0 |
| periodic | 0.1 | B2: Rescaling (1/p) | 3.0828 | 3.9311 | 492.3156 | 798.8421 |
| periodic | 0.1 | SDUM | 7.3289 | 14.6046 | 833.643 | 1192.2192 |
