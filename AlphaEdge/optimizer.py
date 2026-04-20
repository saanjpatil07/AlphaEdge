# optimizer.py
# Core optimization logic for AlphaEdge
#
# Two models are implemented here:
#   1. Classical MV Model   — Markowitz, no real-world constraints
#   2. Constrained MV Model — Lagrange Multiplier + practical constraints
#
# The math follows the reference paper by Mengrui Bao (2025)

import numpy as np
from scipy.optimize import minimize


# ─────────────────────────────────────────────
# MODEL 1 : Classical Mean-Variance (baseline)
# ─────────────────────────────────────────────

def classical_mv(mu: np.ndarray, cov: np.ndarray, target_return: float):
    """
    Solve the classical Markowitz mean-variance problem.

    Objective:    minimise   (1/2) * X^T * G * X   (portfolio variance)
    Constraints:
        X^T * R  = target_return    (achieve the desired return)
        sum(X)   = 1                (invest 100% of the budget)
        X_i >= 0                    (no short selling)

    Parameters:
        mu            : expected return vector (n,)
        cov           : covariance matrix (n, n)
        target_return : the minimum return we want the portfolio to achieve

    Returns:
        weights : optimal allocation weights (n,) or None if infeasible
        port_return  : expected portfolio return
        port_risk    : portfolio standard deviation (risk)
    """
    n = len(mu)

    # Objective: minimise portfolio variance = X^T * G * X
    def portfolio_variance(weights):
        return 0.5 * weights @ cov @ weights

    # Gradient of variance (used by scipy to converge faster)
    def variance_gradient(weights):
        return cov @ weights

    # Constraint 1: sum of weights = 1  (full budget)
    budget_constraint = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }

    # Constraint 2: expected return >= target
    return_constraint = {
        "type": "eq",
        "fun": lambda w: w @ mu - target_return
    }

    # Bounds: each weight between 0 and 1 (long-only, no shorting)
    bounds = [(0, 1)] * n

    # Initial guess: equal weights
    w0 = np.ones(n) / n

    result = minimize(
        portfolio_variance,
        w0,
        jac=variance_gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[budget_constraint, return_constraint],
        options={"ftol": 1e-9, "maxiter": 1000}
    )

    if not result.success:
        return None, None, None

    weights = result.x
    port_return = weights @ mu
    port_risk   = np.sqrt(weights @ cov @ weights)

    return weights, port_return, port_risk


# ─────────────────────────────────────────────
# MODEL 2 : Constrained MV (Lagrange approach)
# ─────────────────────────────────────────────

def constrained_mv(
    mu: np.ndarray,
    cov: np.ndarray,
    target_return: float,
    max_weight: float = 0.4,    # max allocation to any single stock
    min_weight: float = 0.0,    # min allocation (0 = can exclude stock)
    transaction_cost: float = 0.007   # 0.7% transaction cost (from paper)
):
    """
    Solve the generalized MV model with multiple real-world constraints.

    This implements the Lagrange Multiplier Method from the reference paper.

    The Lagrangian is:
        L(X, λ1, λ2) = (1/2) X^T G X
                       + λ1 (r0 − X^T R)
                       + λ2 (1 − e^T X)

    Setting partial derivatives to zero gives the KKT conditions:
        G * X = λ1 * R + λ2 * e
        X^T * R = r0
        sum(X) = 1

    Additional real-world constraints added:
        - Budget: sum(X) = 1
        - Return: X^T * R >= target_return
        - No short-selling: X_i >= 0
        - Diversification cap: X_i <= max_weight  (single asset limit)
        - Transaction cost penalty built into objective

    Parameters:
        mu               : expected return vector
        cov              : covariance matrix
        target_return    : minimum required portfolio return
        max_weight       : maximum fraction in any single asset (default 40%)
        min_weight       : minimum fraction in any single asset (default 0%)
        transaction_cost : proportional cost coefficient Qb (default 0.7%)

    Returns:
        weights      : optimal weights
        port_return  : expected return after costs
        port_risk    : portfolio standard deviation
    """
    n = len(mu)

    # Adjust expected return for transaction costs
    # Net return = gross return − transaction_cost
    mu_net = mu - transaction_cost

    # Objective: minimise variance + penalise transaction costs
    def objective(weights):
        variance = 0.5 * weights @ cov @ weights
        cost_penalty = transaction_cost * np.sum(np.abs(weights))
        return variance + cost_penalty

    def objective_gradient(weights):
        return cov @ weights + transaction_cost * np.sign(weights)

    # Constraint: budget (all money must be invested)
    budget_constraint = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }

    # Constraint: minimum expected return (after costs)
    return_constraint = {
        "type": "ineq",
        "fun": lambda w: w @ mu_net - target_return
    }

    # Bounds: each weight between min_weight and max_weight
    # This is the "trading volume constraint" from the paper
    bounds = [(min_weight, max_weight)] * n

    # Initial guess: equal weights
    w0 = np.ones(n) / n

    result = minimize(
        objective,
        w0,
        jac=objective_gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[budget_constraint, return_constraint],
        options={"ftol": 1e-9, "maxiter": 1000}
    )

    if not result.success:
        return None, None, None

    weights = result.x
    # Zero out tiny weights (numerical noise)
    weights[weights < 1e-4] = 0
    weights = weights / weights.sum()   # renormalise after zeroing

    port_return = weights @ mu_net
    port_risk   = np.sqrt(weights @ cov @ weights)

    return weights, port_return, port_risk


# ─────────────────────────────────────────────
# EFFICIENT FRONTIER
# ─────────────────────────────────────────────

def compute_efficient_frontier(mu, cov, model="constrained", n_points=40, **kwargs):
    """
    Compute the efficient frontier by solving the portfolio problem
    at many different target return levels.

    The efficient frontier = the curve of minimum-risk portfolios
    for every possible expected return level.

    Returns:
        risks   : list of portfolio standard deviations
        returns : list of portfolio expected returns
        weights_list : corresponding weight vectors
    """
    # Range of target returns to try
    r_min = mu.min() * 0.5
    r_max = mu.max() * 0.8
    targets = np.linspace(r_min, r_max, n_points)

    risks, returns, weights_list = [], [], []

    for r0 in targets:
        if model == "classical":
            w, ret, risk = classical_mv(mu, cov, r0)
        else:
            w, ret, risk = constrained_mv(mu, cov, r0, **kwargs)

        if w is not None and risk is not None:
            risks.append(risk)
            returns.append(ret)
            weights_list.append(w)

    return risks, returns, weights_list


# ─────────────────────────────────────────────
# PERFORMANCE METRICS
# ─────────────────────────────────────────────

def compute_sharpe_ratio(portfolio_returns: np.ndarray, risk_free_rate: float = 0.05):
    """
    Sharpe Ratio = (mean_return - risk_free_rate) / std_dev
    
    Measures return earned per unit of risk taken.
    Higher = better. Negative = you're better off in a savings account.
    """
    excess = portfolio_returns.mean() * 252 - risk_free_rate
    std    = portfolio_returns.std()  * np.sqrt(252)
    if std == 0:
        return 0
    return excess / std


def compute_max_drawdown(cumulative_returns: np.ndarray):
    """
    Maximum Drawdown = worst peak-to-trough decline.
    Measures how bad the worst losing streak was.
    """
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    return drawdown.min()


def compute_cumulative_returns(weights: np.ndarray, test_returns: np.ndarray):
    """
    Apply fixed weights to test period daily returns.
    Compute the cumulative (compounded) return over time.
    
    Formula: cumulative[t] = product of (1 + daily_return[i]) for i up to t
    """
    # Daily portfolio return = weighted sum of individual returns
    daily_port = test_returns @ weights
    cumulative  = (1 + daily_port).cumprod() - 1
    return daily_port, cumulative
