# AlphaEdge 📈
**Achieving Investment Alpha through Multi-Constraint Mean-Variance Portfolio Optimization**

LAO Mini Project — K. J. Somaiya School of Engineering  
Team: Saanj Patil · Dhwani Singhal · Prathamesh Patil | Division A, Batch 3

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the dashboard
```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501` in your browser.

---

## File Structure

```
AlphaEdge/
├── app.py           ← Streamlit dashboard (main entry point)
├── optimizer.py     ← Classical MV + Constrained MV + Lagrange math
├── data_loader.py   ← Stock data fetching + return computation
├── charts.py        ← All Plotly visualizations
├── requirements.txt ← Python dependencies
└── README.md
```

---

## Key Concepts (for viva)

| Concept | Where used |
|---|---|
| Covariance Matrix G | `get_stats()` in data_loader.py |
| Quadratic Form X^T G X | `portfolio_variance()` in optimizer.py |
| Lagrange Multiplier Method | `constrained_mv()` in optimizer.py |
| System of Linear Equations | Solved via `scipy.optimize.minimize` (SLSQP) |
| Efficient Frontier | `compute_efficient_frontier()` in optimizer.py |
| Sharpe Ratio | `compute_sharpe_ratio()` in optimizer.py |

---

## Reference
Mengrui Bao (2025). "A Study on Multi-Constraint Portfolio Optimization Based on Lagrange Multiplier Method in Financial Market Risk Management Framework." *International Journal for Housing Science and Its Applications*, Vol. 46, Issue 3, pp. 1188–1201.
