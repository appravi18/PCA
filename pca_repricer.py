"""
PCA-based repricing of a rates options (swaption) book, GPU-accelerated.

Pipeline
--------
1. Market data   : historical swap curve + ATM normal-vol surface from LSEG (lseg.data).
2. PCA           : on daily *absolute* changes of the curve (bp) and of the vol surface (bp vol).
3. Grid          : full revaluation of the book ONCE on a grid in PC-score space
                   (e.g. 3 rate PCs x 1-2 vol PCs), aggregated per book on the GPU.
4. Scenarios     : project each scenario (historical or Monte Carlo) onto the PCs, then
                   interpolate P&L from the grid on the GPU (millions of scenarios / second).
5. Validation    : compare against full revaluation on the full (un-truncated) scenarios, and
                   on PCA-reconstructed scenarios, to separate truncation error from grid error.

Backend: CuPy on GPU if available, NumPy on CPU otherwise (same code, `xp` namespace).
    pip install lseg-data numpy scipy pandas cupy-cuda12x
Run:
    python pca_repricer.py --source lseg --start 2022-01-01      # real data
    python pca_repricer.py --source synthetic                    # offline demo
    python pca_repricer.py --source synthetic --book my_book.csv # your trades
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Backend selection
# --------------------------------------------------------------------------------------
def get_backend(force_cpu: bool = False):
    if not force_cpu and os.environ.get("PCA_FORCE_CPU") != "1":
        try:
            import cupy as cp
            from cupyx.scipy.special import ndtr
            cp.cuda.runtime.getDeviceCount()
            return cp, ndtr, True
        except Exception:
            pass
    from scipy.special import ndtr
    return np, ndtr, False


xp, ndtr, ON_GPU = get_backend()
DTYPE = np.float64  # use float32 on consumer GPUs for ~10-30x throughput (check tolerance)


def to_np(a):
    return a.get() if ON_GPU and hasattr(a, "get") else np.asarray(a)


def sync():
    if ON_GPU:
        xp.cuda.Stream.null.synchronize()


# --------------------------------------------------------------------------------------
# Market data configuration  --  VERIFY RICs ON YOUR ENTITLEMENTS (see find_rics below)
# --------------------------------------------------------------------------------------
CURVE_TENORS = np.array([1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 30], dtype=float)  # years
CURVE_RIC = "USDSROIS{t}Y="        # USD SOFR OIS par swap rates (quoted in %)
VOL_EXPIRIES = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "5Y": 5, "10Y": 10}
VOL_TENORS = {"1Y": 1, "2Y": 2, "5Y": 5, "10Y": 10, "20Y": 20, "30Y": 30}
VOL_RIC = "USD{e}{t}SRNVOL="       # placeholder ATM normal-vol RIC pattern (quoted in bp)
RATE_SCALE = 1e-2                  # % -> decimal
VOL_SCALE = 1e-4                   # bp -> decimal


def find_rics(query: str, top: int = 20):
    """Helper to discover the right RICs for your entitlements, e.g.
    find_rics('USD SOFR swaption ATM normal volatility 1Y 10Y')."""
    import lseg.data as ld
    from lseg.data import discovery
    ld.open_session()
    try:
        return discovery.search(query=query, top=top, select="RIC,DocumentTitle")
    finally:
        ld.close_session()


def _mid(df: pd.DataFrame, rics: list[str]) -> pd.DataFrame:
    """get_history returns MultiIndex (ric, field) columns for several RICs and fields."""
    out = {}
    for r in rics:
        if r not in df.columns.get_level_values(0):
            raise KeyError(f"No data for {r}: check RIC / entitlement")
        sub = df[r].apply(pd.to_numeric, errors="coerce")
        if {"BID", "ASK"} <= set(sub.columns):
            out[r] = sub[["BID", "ASK"]].mean(axis=1, skipna=False).fillna(sub["BID"]).fillna(sub["ASK"])
        else:
            out[r] = sub.iloc[:, 0]
    return pd.DataFrame(out)


def fetch_lseg(start: str, end: str | None = None):
    """Returns (curves [D x nTenor], vols [D x nE x nT]) as decimals, aligned on dates."""
    import lseg.data as ld

    curve_rics = [CURVE_RIC.format(t=int(t)) for t in CURVE_TENORS]
    vol_rics = [VOL_RIC.format(e=e, t=t) for e in VOL_EXPIRIES for t in VOL_TENORS]

    ld.open_session()  # reads lseg-data.config.json (desktop / platform session)
    try:
        def hist(rics):
            frames = []
            for i in range(0, len(rics), 25):  # chunk to stay inside request limits
                frames.append(ld.get_history(universe=rics[i:i + 25], fields=["BID", "ASK"],
                                             start=start, end=end, interval="daily"))
            df = pd.concat(frames, axis=1)
            if not isinstance(df.columns, pd.MultiIndex):  # single RIC case
                df.columns = pd.MultiIndex.from_product([rics, df.columns])
            return _mid(df, rics)

        curve_df = hist(curve_rics)
        vol_df = hist(vol_rics)
    finally:
        ld.close_session()

    data = curve_df.join(vol_df, how="inner").sort_index().ffill(limit=3).dropna()
    curves = data[curve_rics].to_numpy() * RATE_SCALE
    vols = data[vol_rics].to_numpy().reshape(len(data), len(VOL_EXPIRIES), len(VOL_TENORS)) * VOL_SCALE
    return data.index, curves, vols


def synthetic_market(n_days: int = 1000, seed: int = 7):
    """Factor-driven fake history with realistic shapes, for offline testing."""
    rng = np.random.default_rng(seed)
    t = CURVE_TENORS
    lvl, slope, curv = np.ones_like(t), 1 - np.exp(-t / 5), (t / 7) * np.exp(1 - t / 7)
    base = 0.035 + 0.008 * slope - 0.004 * curv
    dz = rng.standard_normal((n_days, 3)) * [7e-4, 4e-4, 2e-4] * rng.standard_t(5, (n_days, 1)) / 1.3
    dcurve = dz @ np.vstack([lvl, -slope + 0.5, curv]) + 1e-5 * rng.standard_normal((n_days, len(t)))
    curves = base + np.cumsum(dcurve, axis=0)

    E = np.array(list(VOL_EXPIRIES.values()))[:, None]
    T = np.array(list(VOL_TENORS.values()))[None, :]
    vbase = 1e-4 * (95 + 25 * np.exp(-E / 2) - 10 * np.log1p(T / 10))
    dv = (-0.6 * dz[:, :1] / 7e-4 * 1.5e-4 + 1.2e-4 * rng.standard_normal((n_days, 1)))  # vol level
    vshape = np.exp(-E / 3) + 0.3
    dvol = dv[:, :, None] * vshape[None] + 2e-6 * rng.standard_normal((n_days, *vbase.shape))
    vols = np.maximum(vbase + np.cumsum(dvol, axis=0) * 0.3, 5e-4)
    return pd.bdate_range(end="2026-12-07", periods=n_days), curves, vols


# --------------------------------------------------------------------------------------
# PCA
# --------------------------------------------------------------------------------------
@dataclass
class PCA:
    components: np.ndarray  # k x n, orthonormal rows
    eigvals: np.ndarray     # k
    explained: np.ndarray   # k, cumulative explained variance ratio

    def scores(self, dx):        # dx: S x n  -> S x k
        return dx @ self.components.T

    def reconstruct(self, z):    # z: S x k -> S x n
        return z @ self.components


def fit_pca(changes: np.ndarray, k: int) -> PCA:
    """PCA of absolute changes (no demeaning of shocks: drift is irrelevant at 1-10d horizons)."""
    cov = np.cov(changes, rowvar=False)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    for i in range(v.shape[1]):  # sign convention: PC1 = parallel up, PC2 = steepener
        ref = v[:, i].sum() if i == 0 else v[-1, i] - v[0, i]
        if ref < 0:
            v[:, i] *= -1
    return PCA(v[:, :k].T.copy(), w[:k], np.cumsum(w)[:k] / w.sum())


# --------------------------------------------------------------------------------------
# Book
# --------------------------------------------------------------------------------------
@dataclass
class Book:
    expiry: np.ndarray    # years
    tenor: np.ndarray     # years (integer, annual fixed leg)
    strike: np.ndarray    # decimal
    notional: np.ndarray  # signed: + long, - short
    is_payer: np.ndarray  # bool
    book_id: np.ndarray   # int, aggregation bucket (desk/book/trader...)


def load_book(path: str) -> Book:
    """CSV columns: expiry_years, tenor_years, strike (decimal), notional (signed), payer (1/0), book."""
    df = pd.read_csv(path)
    return Book(df.expiry_years.to_numpy(float), df.tenor_years.to_numpy(int).astype(float),
                df.strike.to_numpy(float), df.notional.to_numpy(float),
                df.payer.to_numpy(bool), pd.factorize(df.book)[0])


def synthetic_book(n: int, atm_curve: np.ndarray, seed: int = 1) -> Book:
    rng = np.random.default_rng(seed)
    exp = rng.choice([1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10], n)
    ten = rng.choice([1, 2, 5, 10, 20, 30], n).astype(float)
    atm = np.interp(exp + ten, CURVE_TENORS, atm_curve)
    strike = atm + rng.choice([-200, -100, -50, -25, 0, 25, 50, 100, 200], n) * 1e-4
    notional = rng.choice([-1, 1], n) * rng.integers(10, 500, n) * 1e6
    return Book(exp, ten, strike, notional, rng.random(n) < 0.5, rng.integers(0, 8, n))


# --------------------------------------------------------------------------------------
# GPU full-revaluation pricer (Bachelier / normal model, OIS single curve)
#   Replace `price()` with your production pricer for exotics; everything else is unchanged.
# --------------------------------------------------------------------------------------
class SwaptionPricer:
    def __init__(self, book: Book, n_books: int | None = None):
        self.n_books = int(n_books or book.book_id.max() + 1)
        # Trades share (expiry, tenor) pairs: compute forwards/annuities per unique pair only.
        pairs, self.pair_of_trade = np.unique(np.c_[book.expiry, book.tenor], axis=0, return_inverse=True)
        self.pair_of_trade = self.pair_of_trade.ravel()
        self.grid_max = int(np.ceil(pairs.sum(axis=1).max())) + 1
        grid_t = np.arange(1, self.grid_max + 1, dtype=float)

        # par-rate interpolation weights (curve nodes -> annual grid), linear, flat extrapolation
        self.W_par = xp.asarray(_lin_weights(CURVE_TENORS, grid_t), dtype=DTYPE)  # G x nCurve

        # log-DF interpolation for the times each pair needs: expiry, then annual payments
        max_ten = int(pairs[:, 1].max())
        times = pairs[:, :1] + np.arange(0, max_ten + 1)[None, :]           # P x (max_ten+1)
        mask = np.arange(0, max_ten + 1)[None, :] <= pairs[:, 1:2]
        times = np.where(mask, times, 0.0)
        lo = np.clip(np.floor(times).astype(int), 0, self.grid_max - 1)
        self.t_lo, self.t_w = xp.asarray(lo), xp.asarray(times - lo, dtype=DTYPE)
        self.pay_mask = xp.asarray(mask & (np.arange(max_ten + 1)[None, :] > 0), dtype=DTYPE)
        self.end_col = xp.asarray(pairs[:, 1].astype(int))
        self.pair_idx = xp.arange(len(pairs))

        # vol surface bilinear weights per pair (expiry x tenor nodes)
        we = _lin_weights(np.array(list(VOL_EXPIRIES.values())), pairs[:, 0])
        wt = _lin_weights(np.array(list(VOL_TENORS.values())), pairs[:, 1])
        self.W_vol = xp.asarray(np.einsum("pe,pt->pet", we, wt).reshape(len(pairs), -1), dtype=DTYPE)

        self.T = xp.asarray(book.expiry, dtype=DTYPE)
        self.K = xp.asarray(book.strike, dtype=DTYPE)
        self.N = xp.asarray(book.notional, dtype=DTYPE)
        self.phi = xp.asarray(np.where(book.is_payer, 1.0, -1.0), dtype=DTYPE)
        G = np.zeros((len(book.expiry), self.n_books))
        G[np.arange(len(book.expiry)), book.book_id] = 1.0
        self.G = xp.asarray(G, dtype=DTYPE)  # trade -> book aggregation matrix

    def _discount(self, par):
        """Bootstrap annual DFs from par rates (vectorised over scenarios). par: S x G."""
        S, Gn = par.shape
        df = xp.empty((S, Gn + 1), dtype=DTYPE)
        df[:, 0] = 1.0
        annuity = xp.zeros(S, dtype=DTYPE)
        for n in range(1, Gn + 1):
            s = par[:, n - 1]
            df[:, n] = (1.0 - s * annuity) / (1.0 + s)
            annuity += df[:, n]
        return xp.log(df)  # S x (G+1), index = year

    def price(self, curves, vols, per_trade: bool = False):
        """curves: S x nCurve, vols: S x nE x nT (decimals, on device). Returns S x nBooks PV."""
        logdf = self._discount(curves @ self.W_par.T)
        ldf = logdf[:, self.t_lo] * (1 - self.t_w) + logdf[:, xp.minimum(self.t_lo + 1, self.grid_max)] * self.t_w
        dfs = xp.exp(ldf)                                   # S x P x (max_ten+1)
        annuity = (dfs * self.pay_mask).sum(-1)             # S x P
        df_end = dfs[:, self.pair_idx, self.end_col]           # S x P
        fwd = (dfs[..., 0] - df_end) / annuity
        sig = vols.reshape(vols.shape[0], -1) @ self.W_vol.T  # S x P

        p = self.pair_of_trade
        F, A, s = fwd[:, p], annuity[:, p], sig[:, p]        # S x N
        sd = s * xp.sqrt(self.T)
        d = self.phi * (F - self.K) / sd
        pv = self.N * A * (self.phi * (F - self.K) * ndtr(d) + sd * xp.exp(-0.5 * d * d) / np.sqrt(2 * np.pi))
        return pv if per_trade else pv @ self.G

    def price_chunked(self, curves, vols, chunk: int = 512):
        out = [self.price(curves[i:i + chunk], vols[i:i + chunk]) for i in range(0, len(curves), chunk)]
        return xp.concatenate(out, axis=0)


def _lin_weights(nodes, x):
    """Linear interpolation weights matrix (len(x) x len(nodes)), flat extrapolation."""
    x = np.clip(np.asarray(x, float), nodes[0], nodes[-1])
    i = np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 2)
    w = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    W = np.zeros((len(x), len(nodes)))
    W[np.arange(len(x)), i] = 1 - w
    W[np.arange(len(x)), i + 1] = w
    return W


# --------------------------------------------------------------------------------------
# PCA grid: full reval at grid nodes, multilinear interpolation for scenarios (GPU)
# --------------------------------------------------------------------------------------
class PCAGridRepricer:
    def __init__(self, pricer, base_curve, base_vol, rate_pca: PCA, vol_pca: PCA,
                 score_std, n_points=(15, 11, 9, 9), width=6.0, vol_floor=1e-4):
        self.k_r, self.k_v = rate_pca.components.shape[0], vol_pca.components.shape[0]
        self.axes = [np.linspace(-width * s, width * s, n) for s, n in zip(score_std, n_points)]
        nodes = np.array(list(itertools.product(*self.axes)))          # M x (k_r+k_v)
        curves = base_curve + rate_pca.reconstruct(nodes[:, :self.k_r])
        vols = np.maximum(base_vol.ravel() + vol_pca.reconstruct(nodes[:, self.k_r:]), vol_floor)
        vols = vols.reshape(len(nodes), *base_vol.shape)

        t0 = time.perf_counter()
        base_pv = pricer.price(xp.asarray(base_curve[None], DTYPE), xp.asarray(base_vol[None], DTYPE))
        node_pv = pricer.price_chunked(xp.asarray(curves, DTYPE), xp.asarray(vols, DTYPE))
        sync()
        self.build_seconds = time.perf_counter() - t0
        self.n_nodes = len(nodes)
        # grid of P&L per book: shape (n1, ..., nd, nBooks)
        self.grid = (node_pv - base_pv).reshape(*[len(a) for a in self.axes], -1)
        self.axes_dev = [xp.asarray(a, DTYPE) for a in self.axes]

    def pnl(self, z):
        """z: S x d PC scores (device array). Multilinear interpolation -> S x nBooks P&L.
        Linear interpolation commutes with summation, so book-level grids are exact sums of
        trade-level grids: no information is lost by aggregating before interpolating."""
        d = len(self.axes_dev)
        idx, frac = [], []
        for j, ax in enumerate(self.axes_dev):
            x = xp.clip(z[:, j], ax[0], ax[-1])  # flat extrapolation outside the grid (flag these!)
            i = xp.clip(xp.searchsorted(ax, x) - 1, 0, len(ax) - 2)
            idx.append(i)
            frac.append((x - ax[i]) / (ax[i + 1] - ax[i]))
        out = 0.0
        for corner in itertools.product((0, 1), repeat=d):
            w = 1.0
            sel = []
            for j, c in enumerate(corner):
                w = w * (frac[j] if c else 1 - frac[j])
                sel.append(idx[j] + c)
            out = out + w[:, None] * self.grid[tuple(sel)]
        return out

    def pnl_chunked(self, z, chunk=1_000_000):
        return xp.concatenate([self.pnl(z[i:i + chunk]) for i in range(0, len(z), chunk)], axis=0)


# --------------------------------------------------------------------------------------
# Risk helpers
# --------------------------------------------------------------------------------------
def var_es(pnl, q=0.99):
    losses = -np.asarray(pnl)
    v = np.quantile(losses, q)
    return v, losses[losses >= v].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["lseg", "synthetic"], default="synthetic")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--book", default=None, help="CSV of trades (see load_book)")
    ap.add_argument("--n-trades", type=int, default=20_000)
    ap.add_argument("--k-rates", type=int, default=3)
    ap.add_argument("--k-vols", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=1, help="days per scenario (overlapping)")
    ap.add_argument("--mc", type=int, default=1_000_000, help="Monte Carlo scenarios in PC space")
    a = ap.parse_args()

    print(f"Backend: {'CuPy / GPU' if ON_GPU else 'NumPy / CPU'}")
    dates, curves, vols = (fetch_lseg(a.start, a.end) if a.source == "lseg" else synthetic_market())
    print(f"History: {len(dates)} days {dates[0].date()} -> {dates[-1].date()}")

    h = a.horizon
    dcurve = curves[h:] - curves[:-h]
    dvol = (vols[h:] - vols[:-h]).reshape(len(dcurve), -1)

    rate_pca = fit_pca(dcurve, a.k_rates)
    vol_pca = fit_pca(dvol, a.k_vols)
    print("Rate PCs cumulative explained var:", np.round(rate_pca.explained, 4))
    print("Vol  PCs cumulative explained var:", np.round(vol_pca.explained, 4))

    z_hist = np.c_[rate_pca.scores(dcurve), vol_pca.scores(dvol)]   # joint scores keep rate/vol corr
    score_std = z_hist.std(axis=0)

    base_curve, base_vol = curves[-1], vols[-1]
    book = load_book(a.book) if a.book else synthetic_book(a.n_trades, base_curve)
    pricer = SwaptionPricer(book)
    print(f"Book: {len(book.expiry)} swaptions, {pricer.n_books} books, "
          f"{len(np.unique(pricer.pair_of_trade))} unique expiry/tenor pairs")

    n_points = (15, 11, 9, 9, 7, 7)[: a.k_rates] if a.k_rates <= 3 else (9,) * a.k_rates
    n_points = tuple(n_points) + (9, 7)[: a.k_vols]
    grid = PCAGridRepricer(pricer, base_curve, base_vol, rate_pca, vol_pca, score_std, n_points)
    print(f"Grid: {grid.n_nodes} nodes x {len(book.expiry)} trades full reval in {grid.build_seconds:.2f}s")

    # ---- Historical simulation: truth vs PCA-reconstructed vs grid ----
    S = len(dcurve)
    full_c = base_curve + dcurve
    full_v = np.maximum(base_vol + dvol.reshape(S, *base_vol.shape), 1e-4)
    pca_c = base_curve + rate_pca.reconstruct(z_hist[:, :a.k_rates])
    pca_v = np.maximum(base_vol.ravel() + vol_pca.reconstruct(z_hist[:, a.k_rates:]), 1e-4).reshape(S, *base_vol.shape)

    base_pv = pricer.price(xp.asarray(base_curve[None], DTYPE), xp.asarray(base_vol[None], DTYPE))
    t0 = time.perf_counter()
    truth = to_np(pricer.price_chunked(xp.asarray(full_c, DTYPE), xp.asarray(full_v, DTYPE)) - base_pv)
    sync(); t_full = time.perf_counter() - t0
    trunc = to_np(pricer.price_chunked(xp.asarray(pca_c, DTYPE), xp.asarray(pca_v, DTYPE)) - base_pv)
    t0 = time.perf_counter()
    approx = to_np(grid.pnl(xp.asarray(z_hist, DTYPE)))
    sync(); t_grid = time.perf_counter() - t0

    tot = lambda x: x.sum(axis=1)
    T, Tr, A = tot(truth), tot(trunc), tot(approx)
    print(f"\nHistorical sim ({S} scenarios, portfolio level)")
    print(f"  full reval: {t_full:.3f}s   grid interp: {t_grid*1e3:.2f} ms")
    print(f"  P&L std (truth)               : {T.std():,.0f}")
    print(f"  RMSE truncation (PCA vs full) : {np.sqrt(np.mean((Tr - T) ** 2)):,.0f}"
          f"   R^2 = {1 - np.var(Tr - T) / np.var(T):.4f}")
    print(f"  RMSE grid interp (vs PCA reval): {np.sqrt(np.mean((A - Tr) ** 2)):,.0f}")
    print(f"  RMSE total (grid vs full)     : {np.sqrt(np.mean((A - T) ** 2)):,.0f}"
          f"   R^2 = {1 - np.var(A - T) / np.var(T):.4f}")
    for name, x in [("full", T), ("pca-grid", A)]:
        v, es = var_es(x)
        print(f"  99% VaR / ES {name:9s}: {v:>14,.0f} / {es:>14,.0f}")
    out_of_grid = (np.abs(z_hist) > np.array([ax[-1] for ax in grid.axes])).any(axis=1).sum()
    print(f"  scenarios outside grid (flat-extrapolated): {out_of_grid}")

    # ---- Monte Carlo in PC space: this is where the grid pays off ----
    if a.mc:
        rng = np.random.default_rng(0)
        L = np.linalg.cholesky(np.cov(z_hist, rowvar=False))
        z_mc = xp.asarray(rng.standard_normal((a.mc, L.shape[0])) @ L.T, DTYPE)
        t0 = time.perf_counter()
        mc = grid.pnl_chunked(z_mc).sum(axis=1)
        sync(); t_mc = time.perf_counter() - t0
        v, es = var_es(to_np(mc))
        rate = a.mc / t_mc
        print(f"\nMonte Carlo: {a.mc:,} scenarios repriced in {t_mc:.3f}s ({rate:,.0f}/s); "
              f"99% VaR {v:,.0f}  ES {es:,.0f}")
        print(f"  equivalent full reval would take ~{a.mc / S * t_full:,.1f}s")


if __name__ == "__main__":
    main()
