"""Tobit Kalman filter (TKF) for censored demand, following Trapero, Holgado de Frutos & Pedregal (2024, IJF 40:1055-1068),
Eqs. (12)-(16), which build on Allik et al. (2016, IEEE TCST 24:365-371).

Model (local level, Harvey 1989):  a_{t+1} = a_t + eta_t, eta ~ N(0,Q);  D_t = a_t + eps_t, eps ~ N(0,H)
Observation: y_t = min(D_t, S_t) (upper censoring, Eq. 1); y_t >= S_t is treated as censored.
Optional deterministic day-of-week effect (seasonal dummies in the state with zero variance) for daily data.

variant (how the truncated moments in the update step are computed):
  'allik'  : sigma = sqrt(H) in Pun, lambda, c, E(y) and R*   (Allik et al. 2016, original TKF)
  'paper'  : sigma^2 = Z P Z' + H everywhere, R* = sigma^2(...) (Trapero et al. 2024 Eq. 14 as printed)
  'mixed'  : probabilities/E(y) with sigma^2 = ZPZ'+H, R* = H(...)  (collapses to the standard KF when uncensored)
The likelihood (Eq. 15) always uses the one-step predictive density N(Za, ZPZ'+H).
Forecast quantile (Eq. 16): S_{t+1} = F_{t+1} + k sigma_{t+1}, sigma_{t+1} = sqrt(ZPZ'+H).
"""
import numpy as np
from numba import njit
import math

VAR = {"allik": 0, "paper": 1, "mixed": 2}
SQ2 = math.sqrt(2.0); SQ2PI = math.sqrt(2 * math.pi)

@njit(cache=True)
def _Phi(x):
    return 0.5 * math.erfc(-x / SQ2)

@njit(cache=True)
def _phi(x):
    return math.exp(-0.5 * x * x) / SQ2PI

@njit(cache=True)
def _logPhi(x):
    if x > -30:
        return math.log(max(0.5 * math.erfc(-x / SQ2), 1e-300))
    x2 = x * x
    return -0.5 * x2 - math.log(-x) - 0.5 * math.log(2 * math.pi) + math.log(1 - 1 / x2 + 3 / (x2 * x2))

@njit(cache=True)
def tkf_update(a, P, y, S, H, var):
    """One TKF update for a scalar state-observation (Z=1 on the selected state). Returns a_tt, P_tt.
    a, P are scalars here (local level); the seasonal version uses tkf_update_vec."""
    F = P + H
    if not (S < 1e300) or y < S - 1e-9:   # uncensored: standard KF
        K = P / F
        return a + K * (y - a), P - K * P
    s_prob = math.sqrt(F) if var != 0 else math.sqrt(H)
    zeta = (S - a) / s_prob
    Pun = max(_Phi(zeta), 1e-12); Pmax = 1.0 - Pun
    lam = _phi(zeta) / Pun; c = zeta * _phi(zeta)
    Ey = Pun * (a - s_prob * lam) + Pmax * S
    v = y - Ey
    s2R = F if var == 1 else H
    if var == 0:
        s2R = H
    Rstar = s2R * max(1.0 - c / Pun - lam * lam, 1e-12)
    R1 = P * Pun
    R2 = Pun * R1 + Rstar
    L = R1 / R2
    return a + L * v, P - L * R1

@njit(cache=True)
def tkf_run(y, S, Q, H, a0, P0, var, nlik_start):
    """Filter a series. y: sales, S: upper censoring level (inf if not censored). Returns
    (negloglik over t>=nlik_start, a_pred[n+1], F_pred[n+1]) where a_pred[t]=E(a_t|Y_{t-1})."""
    n = y.shape[0]
    a = a0; P = P0; nll = 0.0
    ap = np.empty(n + 1); Fp = np.empty(n + 1)
    for t in range(n):
        F = P + H
        ap[t] = a; Fp[t] = F
        yt = y[t]
        if not math.isnan(yt):
            if t >= nlik_start:
                if S[t] < 1e300 and yt >= S[t] - 1e-9:
                    nll -= _logPhi((a - S[t]) / math.sqrt(F))
                else:
                    e = (yt - a) / math.sqrt(F)
                    nll += 0.5 * e * e + 0.5 * math.log(F) + 0.5 * math.log(2 * math.pi)
            a, P = tkf_update(a, P, yt, S[t], H, var)
        P = P + Q
    ap[n] = a; Fp[n] = P + H
    return nll, ap, Fp

@njit(cache=True)
def _nm2(y, S, a0, P0, var, nlik_start, x0, x1, step, iters):
    """Nelder-Mead on (log Q, log H)."""
    pts = np.empty((3, 2)); f = np.empty(3)
    pts[0, 0] = x0; pts[0, 1] = x1
    pts[1, 0] = x0 + step; pts[1, 1] = x1
    pts[2, 0] = x0; pts[2, 1] = x1 + step
    for i in range(3):
        f[i] = tkf_run(y, S, math.exp(pts[i, 0]), math.exp(pts[i, 1]), a0, P0, var, nlik_start)[0]
    for it in range(iters):
        o = np.argsort(f); pts = pts[o]; f = f[o]
        if abs(f[2] - f[0]) < 1e-8 * (1 + abs(f[0])) and it > 20:
            break
        cen = (pts[0] + pts[1]) / 2
        xr = cen + (cen - pts[2]); fr = tkf_run(y, S, math.exp(xr[0]), math.exp(xr[1]), a0, P0, var, nlik_start)[0]
        if fr < f[0]:
            xe = cen + 2 * (cen - pts[2]); fe = tkf_run(y, S, math.exp(xe[0]), math.exp(xe[1]), a0, P0, var, nlik_start)[0]
            if fe < fr:
                pts[2] = xe; f[2] = fe
            else:
                pts[2] = xr; f[2] = fr
        elif fr < f[1]:
            pts[2] = xr; f[2] = fr
        else:
            xc = cen + 0.5 * (pts[2] - cen); fc = tkf_run(y, S, math.exp(xc[0]), math.exp(xc[1]), a0, P0, var, nlik_start)[0]
            if fc < f[2]:
                pts[2] = xc; f[2] = fc
            else:
                for i in (1, 2):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    f[i] = tkf_run(y, S, math.exp(pts[i, 0]), math.exp(pts[i, 1]), a0, P0, var, nlik_start)[0]
    o = np.argsort(f)
    return pts[o[0], 0], pts[o[0], 1], f[o[0]]

@njit(cache=True)
def tkf_fit(y, S, a0, P0, var, nlik_start, lq_max):
    """ML estimate of (Q, H) (Eq. 15): coarse grid over log(Q/H) then Nelder-Mead. Returns Q, H, nll.
    log Q is capped at log H + lq_max (lq_max large = no cap)."""
    m = 0.0; c = 0
    for v in y:
        if not math.isnan(v):
            m += v; c += 1
    m /= max(c, 1)
    s2 = 0.0
    for v in y:
        if not math.isnan(v):
            s2 += (v - m) ** 2
    s2 = max(s2 / max(c - 1, 1), 1e-4)
    best = 1e300; bq = 0.0; bh = 0.0
    for r in (-8.0, -6.0, -4.0, -2.0, 0.0):
        for hs in (-1.0, 0.0, 1.0):
            lh = math.log(s2) + hs; lq = lh + r
            f = tkf_run(y, S, math.exp(lq), math.exp(lh), a0, P0, var, nlik_start)[0]
            if f < best:
                best = f; bq = lq; bh = lh
    lq, lh, f = _nm2(y, S, a0, P0, var, nlik_start, bq, bh, 1.0, 300)
    if lq > lh + lq_max:
        lq = lh + lq_max
        f = tkf_run(y, S, math.exp(lq), math.exp(lh), a0, P0, var, nlik_start)[0]
    return math.exp(lq), math.exp(lh), f

# ---------------------------------------------------------------------------------------------------------------
# General linear Gaussian state space version: alpha_{t+1} = T alpha_t + eta_t (eta ~ N(0, Qmat)), y_t = Z alpha_t + eps_t.
# Used for the local linear trend (Holt-equivalent, paper Sec. 6.3.2) and for a local level + day-of-week effect
# (daily retail data). Same update equations (Eq. 14) with vector a, matrix P.

@njit(cache=True)
def tkfv_run(y, S, T, Z, Qm, H, a0, P0, var, nlik_start):
    n = y.shape[0]; m = a0.shape[0]
    a = a0.copy(); P = P0.copy(); nll = 0.0
    fp = np.empty(n + 1); Fp = np.empty(n + 1)
    for t in range(n):
        Zt = Z[t]
        za = 0.0
        for i in range(m):
            za += Zt[i] * a[i]
        PZ = P @ Zt
        zpz = 0.0
        for i in range(m):
            zpz += Zt[i] * PZ[i]
        F = zpz + H
        fp[t] = za; Fp[t] = F
        yt = y[t]
        if not math.isnan(yt):
            cens = S[t] < 1e300 and yt >= S[t] - 1e-9
            if t >= nlik_start:
                if cens:
                    nll -= _logPhi((za - S[t]) / math.sqrt(F))
                else:
                    e = (yt - za) / math.sqrt(F)
                    nll += 0.5 * e * e + 0.5 * math.log(F) + 0.5 * math.log(2 * math.pi)
            if not cens:
                K = PZ / F
                a = a + K * (yt - za)
                P = P - np.outer(K, PZ)
            else:
                s_prob = math.sqrt(F) if var != 0 else math.sqrt(H)
                zeta = (S[t] - za) / s_prob
                Pun = max(_Phi(zeta), 1e-12); Pmax = 1.0 - Pun
                lam = _phi(zeta) / Pun; c = zeta * _phi(zeta)
                Ey = Pun * (za - s_prob * lam) + Pmax * S[t]
                v = yt - Ey
                s2R = F if var == 1 else H
                Rstar = s2R * max(1.0 - c / Pun - lam * lam, 1e-12)
                R1 = PZ * Pun
                R2 = Pun * zpz * Pun + Rstar
                L = R1 / R2
                a = a + L * v
                P = P - np.outer(L, R1)
            P = 0.5 * (P + P.T)
        a = T @ a
        P = T @ P @ T.T + Qm
    za = 0.0
    for i in range(m):
        za += Z[n][i] * a[i]
    fp[n] = za; Fp[n] = Z[n] @ P @ Z[n] + H
    return nll, fp, Fp

@njit(cache=True)
def _build_Q(lp, qidx, m):
    Qm = np.zeros((m, m))
    for j in range(qidx.shape[0]):
        Qm[qidx[j], qidx[j]] = math.exp(lp[j])
    return Qm

@njit(cache=True)
def _obj(lp, y, S, T, Z, qidx, a0, P0, var, nls):
    m = a0.shape[0]; k = qidx.shape[0]
    Qm = _build_Q(lp[:k], qidx, m)
    return tkfv_run(y, S, T, Z, Qm, math.exp(lp[k]), a0, P0, var, nls)[0]

@njit(cache=True)
def tkfv_fit(y, S, T, Z, qidx, a0, P0, var, nls, x0, iters):
    """Nelder-Mead over log-variances [log q_j for state qidx[j]..., log H]."""
    d = x0.shape[0]
    pts = np.empty((d + 1, d)); f = np.empty(d + 1)
    for i in range(d + 1):
        pts[i] = x0.copy()
        if i > 0:
            pts[i, i - 1] += 1.0
        f[i] = _obj(pts[i], y, S, T, Z, qidx, a0, P0, var, nls)
    for it in range(iters):
        o = np.argsort(f); pts = pts[o]; f = f[o]
        if abs(f[d] - f[0]) < 1e-8 * (1 + abs(f[0])) and it > 30:
            break
        cen = np.zeros(d)
        for i in range(d):
            cen += pts[i]
        cen /= d
        xr = cen + (cen - pts[d]); fr = _obj(xr, y, S, T, Z, qidx, a0, P0, var, nls)
        if fr < f[0]:
            xe = cen + 2 * (cen - pts[d]); fe = _obj(xe, y, S, T, Z, qidx, a0, P0, var, nls)
            if fe < fr:
                pts[d] = xe; f[d] = fe
            else:
                pts[d] = xr; f[d] = fr
        elif fr < f[d - 1]:
            pts[d] = xr; f[d] = fr
        else:
            xc = cen + 0.5 * (pts[d] - cen); fc = _obj(xc, y, S, T, Z, qidx, a0, P0, var, nls)
            if fc < f[d]:
                pts[d] = xc; f[d] = fc
            else:
                for i in range(1, d + 1):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    f[i] = _obj(pts[i], y, S, T, Z, qidx, a0, P0, var, nls)
    o = np.argsort(f)
    return pts[o[0]], f[o[0]]

def llt_system(n):
    """Local linear trend: states (level, slope)."""
    T = np.array([[1.0, 1.0], [0.0, 1.0]]); Z = np.tile(np.array([1.0, 0.0]), (n + 1, 1))
    return T, Z, np.array([0, 1])

def ll_dow_system(dow):
    """Local level + fixed day-of-week effect (6 free dummies, sum-to-zero), states (level, g1..g6).
    dow: int array length n+H (0..6) for every time point incl. forecast points."""
    m = 7; T = np.eye(m); Z = np.zeros((len(dow), m)); Z[:, 0] = 1.0
    for t, d in enumerate(dow):
        if d < 6:
            Z[t, 1 + d] = 1.0
        else:
            Z[t, 1:] = -1.0
    return T, Z, np.array([0])
