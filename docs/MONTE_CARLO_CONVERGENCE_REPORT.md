# FlowGuard — Monte Carlo Convergence Report (Real CSE-CIC-IDS2018)

**Dataset:** `CSE-CIC-IDS2018` (`01-03-2018`, Protocol A Test, `n=200`, $p=0.05$ Bernoulli, Seeds `42, 123, 456`)  
**Source Data:** [mc_convergence_real_2018.csv](file:///D:/FlowGuard/experiments/results_real_2018/mc_convergence_real_2018.csv)  
**Figure:** `experiments/results_real_2018/figures/fig4_mc_convergence_real2018.png`

---

## 1. Convergence Sweep ($M = 10 \dots 1000$, 3-Seed Mean)
| $M$ | Mean MAE vs $M=1000$ | Var MAE vs $M=1000$ | $q_{95}$ MAE vs $M=1000$ | Decision Agreement | Coverage | Cost / Flow | Latency ($\mu\text{s}$/flow) | Peak Memory (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `0.0136` | `0.00169` | `0.0347` | `0.9883 ± 0.0029` | `0.0950` | `0.1358` | `1,138` | `4.29` |
| `20` | `0.0094` | `0.00117` | `0.0280` | `0.9917 ± 0.0058` | `0.0983` | `0.1353` | `2,262` | `8.33` |
| **`30`** | `0.0077` | `0.00097` | `0.0242` | **`0.9950 ± 0.0050`** | `0.0950` | **`0.1358`** | `3,260` | `12.50` |
| **`50`** | `0.0056` | `0.00073` | `0.0172` | **`0.9967 ± 0.0029`** | `0.0967` | **`0.1355`** | `5,482` | `20.67` |
| `100` | `0.0042` | `0.00052` | `0.0114` | `0.9967 ± 0.0029` | `0.0967` | `0.1355` | `10,846` | `40.82` |
| `250` | `0.0028` | `0.00035` | `0.0076` | `0.9933 ± 0.0029` | `0.0933` | `0.1360` | `27,190` | `100.01` |
| `500` | `0.0019` | `0.00024` | `0.0040` | `0.9933 ± 0.0058` | `0.0933` | `0.1360` | `54,229` | `199.35` |
| `1000` | `0.0013` | `0.00016` | `0.0026` | `0.9917 ± 0.0076` | `0.0917` | `0.1363` | `122,400` | `398.09` |

## 2. Recommended $M$ Selection
Based on stability and cost (not convenience):
- **$M = 30$–$50$** is recommended: decision agreement plateaus at `99.50%–99.67%` with `cost = 0.1355–0.1358` and `12.5–20.7 MB` memory, whereas $M \ge 250$ increases latency (`27–122 ms/flow`) and memory (`100–398 MB`) with negligible cost change (`0.1360–0.1363`).
- **Deployment Note:** Python DataFrame-based inference (`~3.3 ms/flow` at $M=30$ with `tracemalloc` overhead) is suitable for offline/asynchronous collector batching, **not** inline switch forwarding.
