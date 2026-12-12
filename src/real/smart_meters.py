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
