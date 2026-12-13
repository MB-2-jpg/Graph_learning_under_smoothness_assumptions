"""Shared loading and graph helpers for notebooks 11-13 (GoiEner shops and the BDG2 subset)."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import graph_learning as gl
import metrics as mt

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "real" / "extension"
FILES = {"goiener": (EXT / "goiener_2021_100_CNAE47_candidats.csv", None),
         "bdg2": (EXT / "bdg2" / "bdg2_2017_100_electricity.csv",
                  EXT / "bdg2" / "bdg2_2017_100_metadata.csv")}
TEST_WEEKS = np.arange(3, 52, 4)          # held out, as in notebook 10
EPS, MAX_ITER = 1e-6, 30_000


@dataclass
class Meters:
    name: str
    names: np.ndarray
    X_raw: np.ndarray          # (m, T) original units
    X: np.ndarray              # standardised with training-week statistics
    mu: np.ndarray
    sd: np.ndarray
    week: np.ndarray
    how: np.ndarray            # hour of the week, 0 = Monday 00:00
    is_train: np.ndarray
    meta: Optional[pd.DataFrame]

    @property
    def m(self):
        return self.X.shape[0]

    @property
    def is_test(self):
        return ~self.is_train

    @property
    def train_weeks(self):
        return np.setdiff1d(np.arange(52), TEST_WEEKS)

    def weeks(self, ws):
        return np.isin(self.week, ws)


def load(name):
    csv, meta_csv = FILES[name]
    raw = pd.read_csv(csv)
    slot = raw["iso_slot"].str.extract(r"(\d{4})-W(\d{2})-(\d)-(\d{2})").astype(int)
    week, dow, hour = slot[1].to_numpy() - 1, slot[2].to_numpy() - 1, slot[3].to_numpy()
    how = 24 * dow + hour
    X_raw = raw.drop(columns="iso_slot").to_numpy(float).T
    assert X_raw.shape[1] == 52 * 168 and np.all(how == np.tile(np.arange(168), 52))
    is_train = ~np.isin(week, TEST_WEEKS)
    mu = X_raw[:, is_train].mean(1, keepdims=True)
    sd = X_raw[:, is_train].std(1, keepdims=True)
    meta = pd.read_csv(meta_csv, index_col=0) if meta_csv else None
    return Meters(name, raw.columns[1:].to_numpy(), X_raw, (X_raw - mu) / sd, mu, sd,
                  week, how, is_train, meta)


def zvec(X):
    z = gl.pairwise_sq_dists(X)
    return z / z.mean()


def nodes_of(v):
    return int(round((1 + np.sqrt(1 + 8 * v.size)) / 2))


def W_of(w):
    return gl.vec_to_W(w, nodes_of(w))


def density(w):
    return mt.density(W_of(w))


def describe(w):
    Wm = W_of(w)
    return dict(density=mt.density(Wm), **mt.connectivity(Wm))


def solve(z, beta, gamma=0.0, w0=None, start=None, eps=EPS, max_iter=MAX_ITER):
    # model (12) + gamma ||w - w0||^2  ==  model (12) on (z - gamma w0, beta + gamma)
    zt = z if (w0 is None or gamma == 0) else z - gamma * w0
    ws, ds = (None, None) if start is None else start
    w, d, it = gl.fbf_primal_dual(zt, 1.0, beta + gamma, nodes_of(z), max_iter=max_iter,
                                  eps=eps, w0=ws, d0=ds, warn=False)
    return w, d, it


def fbf_steps(z, beta, w, d, K):
    # K iterations of Algorithm 1 (alpha = 1) from the state (w, d); p is the sparse feasible iterate (step 5)
    op = gl.as_op(nodes_of(z))
    g = 0.9 / (2.0 * beta + op.norm)
    p = np.maximum(w, 0.0)
    for _ in range(K):
        y = w - g * (2.0 * beta * w + op.T_dot(d))
        yb = d + g * op.dot(w)
        p = np.maximum(0.0, y - 2.0 * g * z)
        pb = (yb - np.sqrt(yb ** 2 + 4.0 * g)) / 2.0
        q = p - g * (2.0 * beta * p + op.T_dot(pb))
        qb = pb + g * op.dot(p)
        w, d = w - y + q, d - yb + qb
    return w, d, p


def fbf_windows(Z, betas, gamma=0.0, eps=EPS, max_iter=MAX_ITER, check_every=10):
    # Algorithm 1 on all windows at once (alpha = 1):
    # sum_t [2 z_t'w_t - 1'log(S w_t) + beta_t ||w_t||^2] + gamma sum_t ||w_t - w_{t-1}||^2
    T, E = Z.shape
    m = nodes_of(Z[0])
    i, j = np.triu_indices(m, k=1)
    off = (m * np.arange(T))[:, None]
    I, J = (i[None] + off).ravel(), (j[None] + off).ravel()
    b2 = 2.0 * np.asarray(betas, float).reshape(T, 1)

    def grad(W):
        out = b2 * W
        if gamma and T > 1:
            dW = np.diff(W, axis=0)
            dW *= 2.0 * gamma
            out[:-1] -= dW
            out[1:] += dW
        return out

    St = lambda Dm: Dm[:, i] + Dm[:, j]
    Sw = lambda Wm: (np.bincount(I, Wm.ravel(), T * m) + np.bincount(J, Wm.ravel(), T * m)).reshape(T, m)
    if gamma and T > 1:
        g = 0.9 / (b2.max() + 8.0 * gamma + np.sqrt(2.0 * (m - 1)))
    else:
        g = 0.9 / (b2 + np.sqrt(2.0 * (m - 1)))     # independent windows: one step per window
    W, Dv, Z2 = np.zeros((T, E)), np.zeros((T, m)), 2.0 * g * Z
    for it in range(max_iter):
        A = grad(W)
        A += St(Dv)
        Yb = Dv + g * Sw(W)
        P = W - g * A
        P -= Z2
        np.maximum(P, 0.0, out=P)
        Pb = (Yb - np.sqrt(Yb ** 2 + 4.0 * g)) / 2.0
        Dl = W - P
        A = grad(Dl)
        A += St(Dv - Pb)
        A *= g
        A += P                                  # W - Y + Q, with Y and Q linear in (W, P)
        D_new = Pb - g * Sw(Dl)
        if it > 1 and it % check_every == 0 and np.linalg.norm(A - W) <= eps * np.linalg.norm(W) \
                and np.linalg.norm(D_new - Dv) <= eps * np.linalg.norm(Dv):
            break
        W, Dv = A, D_new
    return P, it + 1


def fbf_windows_l1(Z, betas, gamma, eps=EPS, max_iter=MAX_ITER, check_every=10):
    # Algorithm 1 with a second dual variable for the fused-l1 term (alpha = 1):
    # sum_t [2 z_t'w_t - 1'log(S w_t) + beta_t ||w_t||^2] + gamma sum_t ||w_t - w_{t-1}||_1
    T, E = Z.shape
    m = nodes_of(Z[0])
    i, j = np.triu_indices(m, k=1)
    off = (m * np.arange(T))[:, None]
    I, J = (i[None] + off).ravel(), (j[None] + off).ravel()
    b2 = 2.0 * np.asarray(betas, float).reshape(T, 1)
    St = lambda Dm: Dm[:, i] + Dm[:, j]
    Sw = lambda Wm: (np.bincount(I, Wm.ravel(), T * m) + np.bincount(J, Wm.ravel(), T * m)).reshape(T, m)
    Dw = lambda Wm: np.diff(Wm, axis=0)

    def Dt(U):
        out = np.zeros((T, E))
        out[:-1] -= U
        out[1:] += U
        return out

    g = 0.9 / (b2.max() + np.sqrt(2.0 * (m - 1) + 4.0))
    W, Dv, U, Z2 = np.zeros((T, E)), np.zeros((T, m)), np.zeros((T - 1, E)), 2.0 * g * Z
    for it in range(max_iter):
        Y = W - g * (b2 * W + St(Dv) + Dt(U))
        Yd, Yu = Dv + g * Sw(W), U + g * Dw(W)
        P = np.maximum(0.0, Y - Z2)
        Pd = (Yd - np.sqrt(Yd ** 2 + 4.0 * g)) / 2.0
        Pu = np.clip(Yu, -gamma, gamma)
        W_new = W - Y + P - g * (b2 * P + St(Pd) + Dt(Pu))
        D_new = Dv - Yd + Pd + g * Sw(P)
        U_new = U - Yu + Pu + g * Dw(P)
        done = it > 1 and it % check_every == 0 and np.linalg.norm(W_new - W) <= eps * np.linalg.norm(W) \
            and np.linalg.norm(D_new - Dv) <= eps * np.linalg.norm(Dv)
        W, Dv, U = W_new, D_new, U_new
        if done:
            break
    return P, it + 1


def at_density(z, target=6.0, gamma=0.0, w0=None, lo=1e-6, hi=1e3, n_iter=22):
    # bisection on log(beta) with converged solves; density grows with beta
    def run(b, start=None):
        w, d, _ = solve(z, b, gamma, w0, start)
        return w, d, density(w)

    w_lo, d_lo, dens_lo = run(lo)
    if dens_lo >= target:
        return lo, w_lo
    best = (abs(dens_lo - target), lo, w_lo)
    start = (w_lo, d_lo)
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        w, d, dens = run(mid, start)
        start = (w, d)
        if abs(dens - target) < best[0]:
            best = (abs(dens - target), mid, w)
        if dens < target:
            lo = mid
        else:
            hi = mid
        if best[0] < 0.05:
            break
    return best[1], best[2]


def knn_at_density(z, target=6.0):
    m = nodes_of(z)
    ks = np.arange(1, 30)
    dens = np.array([mt.density(mt.knn_graph(z, m, k)) for k in ks])
    k = int(ks[np.argmin(np.abs(dens - target))])
    return k, gl.W_to_vec(mt.knn_graph(z, m, k))


def spectral_labels(Wm, k, seed=0):
    L = np.diag(Wm.sum(1)) - Wm
    _, U = np.linalg.eigh(L)
    E = U[:, :k] / np.maximum(np.linalg.norm(U[:, :k], axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(E)


def profile(M, mask=None):
    mask = M.is_train if mask is None else mask
    return np.stack([M.X[:, mask & (M.how == h)].mean(1) for h in range(168)], axis=1)


LAMBDAS = [1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]


def outage_rmse(M, Wm, P=None, eval_mask=None, val_hours=300, seed=7):
    # each meter hidden in turn (default: test weeks), rebuilt from its neighbours' deviations
    P = profile(M) if P is None else P
    eval_mask = M.is_test if eval_mask is None else eval_mask
    R = M.X - P[:, M.how]
    R_tr, R_ev = R[:, M.is_train], R[:, eval_mask]
    V = R_tr[:, np.random.default_rng(seed).choice(R_tr.shape[1], val_hours, replace=False)]
    Wn = Wm / Wm.sum(1).mean()
    d = Wn.sum(1)
    lam = min(LAMBDAS, key=lambda l: np.mean(((Wn @ V) / (l + d)[:, None] - V) ** 2))
    return float(np.sqrt(np.mean(((Wn @ R_ev) / (lam + d)[:, None] - R_ev) ** 2)))


def profile_rmse(M, P=None):
    P = profile(M) if P is None else P
    return float(np.sqrt(np.mean((M.X - P[:, M.how])[:, M.is_test] ** 2)))


def load_metr_la(seed_split=4):
    # METR-LA (DCRNN): 207 loop detectors, 5-min speeds, Mar-Jun 2012; weekdays only.
    # 0 = missing; network-wide outages dropped, short gaps interpolated, the rest filled by the time-of-day median.
    import h5py
    d = EXT / "metr_la"
    with h5py.File(d / "metr-la.h5", "r") as f:
        X = f["df/block0_values"][:].T.astype(float)
        t = pd.to_datetime(f["df/axis1"][:])
        ids = [c.decode() for c in f["df/block0_items"][:]]
    X[X == 0] = np.nan
    keep = np.isnan(X).mean(0) <= 0.5
    day = np.asarray((t.normalize() - t.normalize()[0]).days)
    tod = np.asarray(t.hour * 12 + t.minute // 5)
    wd = np.asarray(t.dayofweek < 5) & keep
    days = np.unique(day[wd])
    role = np.arange(days.size) % seed_split
    train = wd & np.isin(day, days[role <= 1])
    val = wd & np.isin(day, days[role == 2])
    test = wd & np.isin(day, days[role == 3])
    X = pd.DataFrame(X.T).interpolate(limit=12, limit_area="inside").to_numpy().T
    prof = np.stack([np.nanmedian(X[:, train & (tod == k)], 1) for k in range(288)], 1)
    X = np.where(np.isnan(X), prof[:, tod], X)
    mu, sd = X[:, train].mean(1, keepdims=True), X[:, train].std(1, keepdims=True)
    Xs = (X - mu) / sd
    R = Xs - ((prof - mu) / sd)[:, tod]
    idx = {s: k for k, s in enumerate(ids)}
    m = len(ids)
    Dm = np.full((m, m), np.inf)
    for a, b, c in pd.read_csv(d / "distances_la_2012.csv").itertuples(index=False):
        if str(a) in idx and str(b) in idx:
            Dm[idx[str(a)], idx[str(b)]] = c
    A = np.exp(-(Dm / Dm[np.isfinite(Dm)].std()) ** 2)
    A[A < 0.1] = 0.0
    np.fill_diagonal(A, 0.0)
    A = np.maximum(A, A.T)
    return dict(X=Xs, R=R, tod=tod, day=day, train=train, val=val, test=test, ids=np.array(ids), road=A)


def weekly_windows(M, seed=0):
    # one window per ISO week; per week one validation day and one test day held out
    rng = np.random.default_rng(seed)
    held = np.array([rng.choice(7, 2, replace=False) for _ in range(52)])
    dow = np.arange(M.X.shape[1]) // 24 % 7
    val = np.isin(M.week * 7 + dow, np.arange(52) * 7 + held[:, 0])
    te = np.isin(M.week * 7 + dow, np.arange(52) * 7 + held[:, 1])
    fit = ~(val | te)
    P = np.stack([M.X[:, fit & (M.how == h)].mean(1) for h in range(168)], 1)
    Z = np.stack([zvec(M.X[:, fit & (M.week == t)]) for t in range(52)])
    return dict(R=M.X - P[:, M.how], Z=Z, val=val, te=te, fit=fit, win=M.week)


def metr_windows(L, hours=2):
    # one window per block of `hours` hours of the weekday, pooled over the fit days
    w = L["tod"] // (12 * hours)
    held = L["val"] | L["test"]
    return dict(R=L["R"][:, held], win=w[held], val=L["val"][held], te=L["test"][held], road=gl.W_to_vec(L["road"]),
                Z=np.stack([zvec(L["X"][:, L["train"] & (w == b)]) for b in range(24 // hours)]))


def window_scores(S, Ws, lams=(0.01, 0.1, 0.3, 1.0)):
    # outage RMSE on the held-out hours of each window with that window's graph; lambda chosen on validation
    T = len(S["Z"])

    def mse(mask):
        out = np.zeros((len(lams), T))
        for t in range(T):
            Wm = W_of(Ws[min(t, len(Ws) - 1)])
            Wn = Wm / max(Wm.sum(1).mean(), 1e-12)
            d = Wn.sum(1)
            Rt = S["R"][:, mask & (S["win"] == t)]
            for k, lam in enumerate(lams):
                out[k, t] = np.mean(((Wn @ Rt) / (lam + d)[:, None] - Rt) ** 2)
        return out

    ev, et = mse(S["val"]), mse(S["te"])
    k = ev.mean(1).argmin()
    out = dict(val=float(np.sqrt(ev[k].mean())), test=float(np.sqrt(et[k].mean())), test_windows=et[k],
               density=np.array([density(w) for w in Ws]))
    if "road" in S:
        out["F_road"] = np.array([mt.f_measure(w, S["road"]) for w in Ws])
    return out


def dtw_sq_banded(Xs, band=3):
    # squared-cost DTW between all pairs of rows, Sakoe-Chiba band (notebook 10); returns the upper-triangle vector
    ms, n = Xs.shape
    I, J = np.triu_indices(ms, k=1)
    K = 2 * band + 1
    Xp = np.full((ms, n + 2 * band), np.nan)
    Xp[:, band:band + n] = Xs
    prev = None
    for t in range(n):
        cost = (Xs[I, t][:, None] - Xp[J, t:t + K]) ** 2
        cost[np.isnan(cost)] = np.inf
        if t == 0:
            cur = np.full_like(cost, np.inf)
            cur[:, band] = cost[:, band]
            for k in range(band + 1, K):
                cur[:, k] = cost[:, k] + cur[:, k - 1]
        else:
            up = np.full_like(prev, np.inf)
            up[:, :-1] = prev[:, 1:]
            cur = cost + np.minimum(prev, up)
            for k in range(1, K):
                np.minimum(cur[:, k], cost[:, k] + cur[:, k - 1], out=cur[:, k])
        prev = cur
    return prev[:, band]
