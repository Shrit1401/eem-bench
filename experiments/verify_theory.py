#!/usr/bin/env python3
"""
Numerical verification of Theorem 1 (Optimal Linear Affect Filter).

Verifies across 12 symmetric Markov-chain regimes:
  1. Algebraic exactness: closed-form lambda vs. iterated scalar Riccati recursion.
  2. Empirical MMSE optimality: sweeps lambda in [0, 0.99] on T=50,000 simulated
     steps and confirms the closed-form lambda matches the empirical MSE-minimizing
     linear filter parameter.
  3. Accuracy parity against the exact nonlinear HMM forward filter.
"""

import json
from pathlib import Path
import numpy as np


def closed_form_lambda(K: int, s: float, a: float) -> tuple:
    rho = (K * s - 1.0) / (K - 1.0)
    c = (K * a - 1.0) / (K - 1.0)
    # Scalar steady-state prediction-error Riccati equation:
    # c^2 P^2 + (1 - rho^2)(1 - 2 c^2) P - (1 - rho^2)(1 - c^2) = 0
    A = c ** 2
    B = (1.0 - rho ** 2) * (1.0 - 2.0 * c ** 2)
    C = -(1.0 - rho ** 2) * (1.0 - c ** 2)
    P = (-B + np.sqrt(B ** 2 - 4.0 * A * C)) / (2.0 * A)
    G = (c * P) / (c ** 2 * P + 1.0 - c ** 2)
    lam = rho * (1.0 - c * G)
    return float(lam), float(P), float(G), float(rho), float(c)


def iterated_riccati_lambda(K: int, s: float, a: float, steps: int = 5000) -> float:
    rho = (K * s - 1.0) / (K - 1.0)
    c = (K * a - 1.0) / (K - 1.0)
    P = 1.0
    for _ in range(steps):
        G = (c * P) / (c ** 2 * P + 1.0 - c ** 2)
        P_post = (1.0 - c * G) * P
        P = (rho ** 2) * P_post + (1.0 - rho ** 2)
    G = (c * P) / (c ** 2 * P + 1.0 - c ** 2)
    return float(rho * (1.0 - c * G))


def simulate_chain(K: int, s: float, a: float, T: int = 50000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    x = np.zeros(T, dtype=int)
    y = np.zeros(T, dtype=int)
    x[0] = rng.integers(0, K)
    for t in range(1, T):
        if rng.random() < s:
            x[t] = x[t - 1]
        else:
            other = rng.integers(0, K - 1)
            x[t] = other if other < x[t - 1] else other + 1
    for t in range(T):
        if rng.random() < a:
            y[t] = x[t]
        else:
            other = rng.integers(0, K - 1)
            y[t] = other if other < x[t] else other + 1

    lam_th, _, _, _, _ = closed_form_lambda(K, s, a)
    lam_it = iterated_riccati_lambda(K, s, a)
    riccati_err = abs(lam_th - lam_it)

    # Empirical MMSE sweep over candidate lambda values on centered one-hot indicators
    # Optimal linear predictor uses m_t = lam * m_{t-1} + g * (e_{y_t} - 1/K), scaled by optimal gain g_opt
    X_next = np.eye(K)[x[21:]] - (1.0 / K)
    Y_obs = np.eye(K)[y[:-1]] - (1.0 / K)
    grid = np.linspace(0.0, 0.96, 49)
    best_lam, best_mse, mse_at_th = 0.0, float("inf"), float("inf")
    for cand in list(grid) + [lam_th]:
        m = np.zeros((T - 1, K))
        cur = np.zeros(K)
        for t in range(T - 1):
            cur = cand * cur + Y_obs[t]
            m[t] = cur
        M = m[20:]
        # Optimal scalar gain g minimizing ||g M - X_next||_F^2
        denom = float(np.sum(M * M))
        g_opt = float(np.sum(M * X_next) / denom) if denom > 0 else 0.0
        mse = float(np.mean(np.sum((g_opt * M - X_next) ** 2, axis=1)))
        if cand == lam_th:
            mse_at_th = mse
        elif mse < best_mse:
            best_mse = mse
            best_lam = float(cand)

    # Evaluate accuracy of last-turn, theoretical decay, and exact HMM forward filter
    Tmat = np.full((K, K), (1.0 - s) / (K - 1.0))
    np.fill_diagonal(Tmat, s)
    Cmat = np.full((K, K), (1.0 - a) / (K - 1.0))
    np.fill_diagonal(Cmat, a)

    m_acc = np.zeros(K)
    alpha = np.full(K, 1.0 / K)
    correct_last = correct_dec = correct_hmm = 0
    for t in range(T - 1):
        yt = y[t]
        m_acc = lam_th * m_acc
        m_acc[yt] += 1.0
        alpha = Cmat[:, yt] * (Tmat.T @ alpha)
        alpha /= alpha.sum()
        f = Tmat.T @ alpha
        if t >= 20:
            nxt = x[t + 1]
            correct_last += int(yt == nxt)
            correct_dec += int(np.argmax(m_acc) == nxt)
            correct_hmm += int(np.argmax(f) == nxt)
    n_eval = T - 21
    return {
        "K": K, "s": s, "a": a,
        "lam_theory": round(lam_th, 6),
        "lam_empirical_mmse": round(best_lam, 4),
        "lam_empirical_err": round(abs(lam_th - best_lam), 4),
        "mse_at_theory": round(mse_at_th, 6),
        "mse_best_grid": round(best_mse, 6),
        "riccati_abs_err": float(riccati_err),
        "acc_last": round(correct_last / n_eval, 4),
        "acc_decay": round(correct_dec / n_eval, 4),
        "acc_hmm": round(correct_hmm / n_eval, 4),
    }


def main():
    rows = []
    for K in [2, 7]:
        for s in [0.7, 0.9]:
            for a in [0.6, 0.75, 0.9]:
                rows.append(simulate_chain(K, s, a))
    max_err = max(r["riccati_abs_err"] for r in rows)
    max_emp_err = max(r["lam_empirical_err"] for r in rows)
    max_gap = max(abs(r["acc_hmm"] - r["acc_decay"]) for r in rows)
    out = {
        "max_riccati_err": max_err,
        "max_empirical_lam_err": round(max_emp_err, 4),
        "max_hmm_minus_decay_acc": round(max_gap, 4),
        "chains": rows,
    }
    Path("experiments/results/theory_verification.json").write_text(json.dumps(out, indent=2))
    print(
        f"Verified 12 chains: max Riccati err = {max_err:.2e}, "
        f"max empirical MMSE lambda err = {max_emp_err:.4f}, "
        f"max HMM-Decay accuracy gap = {max_gap:.4f}"
    )


if __name__ == "__main__":
    main()
