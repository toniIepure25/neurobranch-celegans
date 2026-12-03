"""Exact time-domain likelihood for the two-state observation model: the independent implementation that the
Whittle approximation must agree with before any biological number is reported.

    x' = a x + w
    s' = a x + gamma s + w        (s_t = gamma s_{t-1} + x_t  =>  s_{t+1} = gamma s_t + x_{t+1})
    y  = c s + v

State z = [x, s], A = [[a, 0], [a, gamma]], process noise B w with B = [1, 1]' and w ~ N(0, q), so
Q = q [[1,1],[1,1]]; H = [0, c]; R = r.
"""

from __future__ import annotations

import numpy as np


def kalman_nll(y: np.ndarray, a: float, gamma: float, q: float, c: float, r: float) -> float:
    A = np.array([[a, 0.0], [a, gamma]])
    Q = q * np.array([[1.0, 1.0], [1.0, 1.0]])
    H = np.array([[0.0, c]])
    z = np.zeros(2)
    # stationary covariance: P = A P A' + Q, solved by fixed-point iteration
    P = np.eye(2)
    for _ in range(500):
        P_new = A @ P @ A.T + Q
        if np.max(np.abs(P_new - P)) < 1e-12:
            P = P_new
            break
        P = P_new
    nll = 0.0
    n = len(y)
    for t in range(n):
        # predict
        z = A @ z
        P = A @ P @ A.T + Q
        # update
        S = float(H @ P @ H.T) + r
        e = float(y[t] - (H @ z)[0])
        K = (P @ H.T).ravel() / S
        z = z + K * e
        P = P - np.outer(K, H @ P)
        nll += 0.5 * (np.log(S) + e * e / S + np.log(2 * np.pi))
    return float(nll / n)
