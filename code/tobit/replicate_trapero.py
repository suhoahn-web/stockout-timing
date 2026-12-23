"""Replicate the Monte Carlo study of Trapero et al. (2024, IJF), Section 6.3 (Tables 4-7), to validate tkf.py.
DGPs: normal iid N(100,20); IMA(1,1) theta=-0.95, sigma=20, +100; IMA(2,2) theta=(1.985,-0.99)... (see paper Eq. 19).
n=250, first 50% in-sample, h=1, closed loop: sales y_t = min(D_t, S_t), S_t = method's own CSL quantile forecast (Eq. 16).
Assumptions not stated in the paper (documented): first W=10 periods are an uncensored start-up; in-sample parameters are
re-estimated 3 times because the in-sample censoring itself depends on the forecasts; parameters fixed in the hold-out.
Usage: python replicate_trapero.py <dgp: iid|ima1|ima2> <reps> <variant> <out.csv>"""
import sys, math, numpy as np, pandas as pd
from numba import njit
from scipy.stats import norm
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tkf import tkf_run, tkf_fit, tkf_update, VAR, tkfv_run, tkfv_fit, llt_system

N = 250; NIN = 125; W = 10; CSLS = [0.8, 0.85, 0.9, 0.95, 0.99]

@njit(cache=True)
def ses_loop(D, alpha, sig, k, F0, W):
    n = D.shape[0]; y = np.empty(n); S = np.empty(n); Fc = np.empty(n); F = F0
    for t in range(n):
        Fc[t] = F; S[t] = F + k * sig if t >= W else 1e308
        y[t] = min(D[t], S[t]); F = alpha * y[t] + (1 - alpha) * F
    return y, S, Fc

@njit(cache=True)
def ses_fit(y, F0, nin):
    best = 1e300; ba = 0.1
    for i in range(1, 100):
        a = i / 100.0; F = F0; s = 0.0
        for t in range(nin):
            s += (y[t] - F) ** 2; F = a * y[t] + (1 - a) * F
        if s < best:
            best = s; ba = a
    return ba, math.sqrt(best / nin)

@njit(cache=True)
def _ndtri_approx(p):
    # Acklam's inverse normal approximation (rel. err < 1.2e-9 after one Halley step is not needed here)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5; r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

@njit(cache=True)
def ces_quant(Fh, s2h, ph, k):
    """Nahmias (1994) Eqs. (10)-(11): corrected mean/sd from uncensored-part estimates."""
    p = min(max(ph, 0.02), 0.999)
    z = _ndtri_approx(p); fz = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    den = 1 - z * fz / p - (fz / p) ** 2
    s2 = s2h / max(den, 1e-3); st = math.sqrt(max(s2, 1e-9))
    Ft = Fh + st * fz / p
    return Ft, st

@njit(cache=True)
def ces_loop(D, alpha, k, F0, s20, p0, W):
    n = D.shape[0]; y = np.empty(n); S = np.empty(n); Fc = np.empty(n)
    Fh = F0; s2 = s20; ph = p0
    for t in range(n):
        Ft, st = ces_quant(Fh, s2, ph, k)
        Fc[t] = Ft; S[t] = Ft + k * st if t >= W else 1e308
        y[t] = min(D[t], S[t])
        if y[t] < S[t] - 1e-9:
            e = y[t] - Fh
            Fh = alpha * y[t] + (1 - alpha) * Fh
            s2 = alpha * e * e + (1 - alpha) * s2
            ph = alpha * 1.0 + (1 - alpha) * ph
        else:
            ph = alpha * 0.0 + (1 - alpha) * ph
    return y, S, Fc

@njit(cache=True)
def ces_fit(y, S, F0, nin):
    best = 1e300; ba = 0.1
    for i in range(1, 100):
        a = i / 100.0; F = F0; s = 0.0
        for t in range(nin):
            if y[t] < S[t] - 1e-9:
                s += (y[t] - F) ** 2; F = a * y[t] + (1 - a) * F
        if s < best:
            best = s; ba = a
    return ba

@njit(cache=True)
def tkf_loop(D, Q, H, k, a0, P0, W, var):
    n = D.shape[0]; y = np.empty(n); S = np.empty(n); Fc = np.empty(n); a = a0; P = P0
    for t in range(n):
        F = P + H; Fc[t] = a
        S[t] = a + k * math.sqrt(F) if t >= W else 1e308
        y[t] = min(D[t], S[t])
        a, P = tkf_update(a, P, y[t], S[t], H, var)
        P = P + Q
    return y, S, Fc


@njit(cache=True)
def holt_loop(D, al, be, sig, k, l0, b0, W):
    n = D.shape[0]; y = np.empty(n); S = np.empty(n); l = l0; b = b0
    for t in range(n):
        F = l + b; S[t] = F + k * sig if t >= W else 1e308
        y[t] = min(D[t], S[t]); ln = al * y[t] + (1 - al) * (l + b); b = be * (ln - l) + (1 - be) * b; l = ln
    return y, S

@njit(cache=True)
def holt_fit(y, l0, b0, nin):
    best = 1e300; ba = 0.1; bb = 0.1
    for i in range(1, 50):
        for j in range(1, 50):
            al = i / 50.0; be = j / 50.0; l = l0; b = b0; s = 0.0
            for t in range(nin):
                F = l + b; s += (y[t] - F) ** 2
                ln = al * y[t] + (1 - al) * F; b = be * (ln - l) + (1 - be) * b; l = ln
            if s < best:
                best = s; ba = al; bb = be
    return ba, bb, math.sqrt(best / nin)

def tkf_llt_loop(D, lp, k, a0, P0, W, var, T, Z, qidx):
    """closed loop for vector TKF: filter step by step (re-runs filter on the prefix; n is small)."""
    n = len(D); y = np.full(n, np.nan); S = np.full(n, np.inf)
    Qm = np.diag(np.exp(lp[:2])); H = math.exp(lp[2])
    for t in range(n):
        _, fp, Fp = tkfv_run(y[:t], S[:t], T, Z[:t + 1], Qm, H, a0, P0, var, 1)
        S[t] = fp[t] + k * math.sqrt(Fp[t]) if t >= W else np.inf
        y[t] = min(D[t], S[t])
    return y, np.where(np.isfinite(S), S, 1e308)

def run_rep_trend(D, k, var):
    out = {}
    x = np.arange(W); b0, l0 = np.polyfit(x, D[:W], 1); l0 = l0 + b0 * (W - 1) - b0 * (W - 1)  # level at t=0
    s0 = np.var(D[:W] - (l0 + b0 * x), ddof=2)
    # Holt: states start at t=-1 so that first forecast = l0
    al, be, sig = 0.1, 0.1, math.sqrt(s0)
    for it in range(3):
        y, S = holt_loop(D[:NIN], al, be, sig, k, l0 - b0, b0, W)
        al, be, sig = holt_fit(y, l0 - b0, b0, NIN)
    y, S = holt_loop(D, al, be, sig, k, l0 - b0, b0, W); out["Holt"] = S
    T, Z, qidx = llt_system(N)
    a0 = np.array([l0, b0]); P0 = np.diag([s0, s0 / 10]) * float(__import__("os").environ.get("P0MULT", "1"))
    lp = np.array([math.log(s0) - 6, math.log(s0) - 10, math.log(s0)])
    for it in range(3):
        y, S = tkf_llt_loop(D[:NIN], lp, k, a0, P0, W, var, T, Z, qidx)
        Sc = np.where(np.arange(NIN) >= W, S, np.inf)
        lp, _ = tkfv_fit(y, Sc, T, Z[:NIN + 1], qidx, a0, P0, var, 1, lp, 400)
    y, S = tkf_llt_loop(D, lp, k, a0, P0, W, var, T, Z, qidx); out["TKF"] = S
    return out

def gen(dgp, rng):
    e = rng.normal(0, 20, N + 2)
    if dgp == "iid":
        return 100 + e[:N]
    if dgp == "ima1":   # (1-B)y = (1 - 0.95B) e   (theta1 = -0.95 in the paper's (1+B theta) notation)
        x = np.cumsum(e[1:N + 1] - 0.95 * e[:N]); return 100 + x
    if dgp == "ima2":   # (1-B)^2 y = (1 + 1.985B... ) -- paper: theta1=1.985, theta2=-0.99  (as printed)
        th1, th2 = -1.985, 0.99   # see note in report: printed signs give a non-invertible MA; we use the invertible mirror
        u = e[2:N + 2] + th1 * e[1:N + 1] + th2 * e[:N]
        return 100 + np.cumsum(np.cumsum(u))

def run_rep(D, k, var):
    out = {}
    # ---- SES
    F0 = D[:W].mean(); alpha, sig = 0.1, D[:W].std(ddof=1)
    for it in range(3):
        y, S, _ = ses_loop(D[:NIN], alpha, sig, k, F0, W)
        alpha, sig = ses_fit(y, F0, NIN)
    y, S, F = ses_loop(D, alpha, sig, k, F0, W); out["SES"] = S
    # ---- CES
    alpha = 0.1; F0c, s20, p0 = D[:W].mean(), D[:W].var(ddof=1), 0.9
    for it in range(3):
        y, S, _ = ces_loop(D[:NIN], alpha, k, F0c, s20, p0, W)
        unc = y < S - 1e-9
        F0c, s20, p0 = y[unc].mean(), y[unc].var(ddof=1), unc[W:].mean()
        alpha = ces_fit(y, S, F0c, NIN)
    y, S, F = ces_loop(D, alpha, k, F0c, s20, p0, W); out["CES"] = S
    # ---- TKF (local level)
    a0, P0 = D[:W].mean(), D[:W].var(ddof=1)
    Q, H = 0.01 * P0, P0
    for it in range(3):
        y, S, _ = tkf_loop(D[:NIN], Q, H, k, a0, P0, W, var)
        Q, H, _ = tkf_fit(y, np.where(np.arange(NIN) >= W, S, np.inf), a0, P0, var, 1, 50.0)
    y, S, F = tkf_loop(D, Q, H, k, a0, P0, W, var); out["TKF"] = S
    return out

if __name__ == "__main__":
    dgp, reps, variant, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    var = VAR[variant]; rng = np.random.default_rng(2024); rows = []
    for r in range(reps):
        D = gen(dgp, rng)
        for csl in CSLS:
            k = norm.ppf(csl); res = run_rep_trend(D, k, var) if dgp == 'ima2' else run_rep(D, k, var)
            for m, S in res.items():
                Dh, Sh = D[NIN:], S[NIN:]
                pin = np.where(Dh >= Sh, csl * (Dh - Sh), (1 - csl) * (Sh - Dh)).mean()
                rows.append((r, csl, m, (Dh <= Sh).mean(), Sh.mean() / D[:NIN].mean(), np.maximum(Dh - Sh, 0).mean(), pin))
    df = pd.DataFrame(rows, columns=["rep", "csl", "method", "ach_csl", "inv", "lost", "pinball"])
    df.to_csv(outp, index=False)
    print(df.groupby(["csl", "method"])[["ach_csl", "inv", "lost", "pinball"]].mean().unstack("method").round(3).to_string())
