"""
Simulateur multi-actifs : worst-of, best-of, moyenne, avec niveaux de reference moyennes.

Meme interface que MarketSimulator et BasketSimulator :
    .spot, .r, .simulate_paths(times, n_sims) -> ndarray (n_sims, len(times))
ProductEngine l'utilise donc sans modification : le simulateur renvoie un niveau
AGREGE = spot x performance agregee, et le moteur calcule ratio = niveau / spot.

Trois briques du registre sont portees ici :

  BKT-02 / BKT-03   agregation "worst" (minimum des performances), "best" (maximum),
                    "average" (moyenne equipondere ou ponderee).
  REF-02            fixing initial MOYENNE : la reference de chaque actif est la moyenne
                    de ses niveaux aux dates `initial_avg_times` (ex. 28 releves
                    hebdomadaires), pas le cours du jour 0.
  REF-05 / REF-04   niveau OBSERVE moyenne : a chaque date de constatation, le niveau de
                    chaque actif est la moyenne de ses niveaux sur `avg_points` dates
                    espacees regulierement sur la fenetre `avg_window_years` qui precede
                    la date (ex. moyenne mensuelle des 6 derniers mois, ou moyenne de
                    fixing final).

Chaque actif porte sa propre volatilite et son propre rendement du dividende. Le decrement
en % par an s'applique a chaque actif. Un decrement en POINTS se definit sur le niveau d'un
indice : il n'est accepte que pour UN seul actif (indice decremente avec fixing moyenne).
"""
from __future__ import annotations

import numpy as np

_BIG = 5_000_000


class MultiAssetSimulator:
    def __init__(self, spot: float, r: float, sigmas, corr, div_yields=None,
                 drift: float | None = None, aggregation: str = "worst", weights=None,
                 initial_avg_times=None, avg_window_years: float = 0.0, avg_points: int = 0,
                 avg_final_only: bool = False,
                 decrement_rate: float = 0.0, decrement_points: float = 0.0,
                 steps_per_year: int = 12, seed=None):
        if aggregation not in ("worst", "best", "average"):
            raise ValueError("aggregation doit etre worst, best ou average")
        self.spot = float(spot)
        self.r = float(r)
        self.mu = float(r) if drift is None else float(drift)
        self.sigma = np.asarray(sigmas, dtype=float)
        k = self.sigma.size
        self.k = k
        self.corr = np.asarray(corr, dtype=float).reshape(k, k)
        self.q = np.zeros(k) if div_yields is None else np.asarray(div_yields, dtype=float)
        self.aggregation = aggregation
        w = np.ones(k) if weights is None else np.asarray(weights, dtype=float)
        self.w = w / w.sum()
        self.init_times = np.asarray(sorted(initial_avg_times), dtype=float) \
            if initial_avg_times is not None and len(initial_avg_times) else np.array([])
        self.avg_window = float(avg_window_years)
        self.avg_points = int(avg_points)
        self.avg_final_only = bool(avg_final_only)
        self.dec_rate = float(decrement_rate)
        self.dec_pts = float(decrement_points)
        if self.dec_pts and k != 1:
            raise ValueError("Un décrément en points ne s'applique qu'à un seul sous-jacent.")
        self.steps_per_year = int(steps_per_year)
        self.rng = np.random.default_rng(seed)
        try:
            self.L = np.linalg.cholesky(self.corr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Matrice de correlation non definie positive.") from exc

    # ------------------------------------------------------------------
    def _obs_windows(self, times):
        """Pour chaque date, les instants dont on prend la moyenne (un seul = pas de moyenne)."""
        out = []
        last = len(times) - 1
        for i, t in enumerate(times):
            # avg_final_only : seule la derniere date (fixing final) est moyennee
            if self.avg_points > 1 and self.avg_window > 0 and (not self.avg_final_only or i == last):
                ts = np.linspace(max(t - self.avg_window, 1e-9), t, self.avg_points)
                out.append(np.round(ts, 8))
            else:
                out.append(np.array([round(float(t), 8)]))
        return out

    def simulate_paths(self, times, n_sims: int) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        windows = self._obs_windows(times)
        need = np.unique(np.concatenate([[0.0], self.init_times] + windows))
        T = float(max(times[-1], need[-1]))
        n_reg = max(int(np.ceil(T * self.steps_per_year)), 1)
        grid = np.unique(np.round(np.concatenate([np.linspace(0.0, T, n_reg + 1), need]), 8))
        dts = np.diff(grid)
        pos_of = {round(float(t), 8): i for i, t in enumerate(grid)}
        need_pos = sorted({pos_of[round(float(t), 8)] for t in need})
        slot = {p: j for j, p in enumerate(need_pos)}      # position de grille -> colonne stockee

        k = self.k
        mu_i = self.mu - self.q - 0.5 * self.sigma ** 2
        if self.dec_rate:
            mu_i = mu_i + np.log(1.0 - self.dec_rate)
        out_dtype = float if n_sims * times.size <= _BIG else np.float32
        out = np.empty((n_sims, times.size), dtype=out_dtype)

        # lots dimensionnes pour que (lot x dates stockees x actifs) reste raisonnable
        batch = int(max(500, min(20000, 3_000_000 // max(len(need_pos) * k, 1))))
        init_cols = [slot[pos_of[round(float(t), 8)]] for t in self.init_times]
        win_cols = [[slot[pos_of[round(float(t), 8)]] for t in w] for w in windows]

        for start in range(0, n_sims, batch):
            m = min(batch, n_sims - start)
            X = np.ones((m, k))
            lev = np.full(m, self.spot)            # niveau de l'indice decremente (k = 1)
            store = np.empty((m, len(need_pos), k))
            if 0 in slot:
                store[:, slot[0], :] = 1.0
            for j, dt in enumerate(dts):
                dW = self.rng.standard_normal((m, k)) @ self.L.T
                Xn = X * np.exp(mu_i * dt + self.sigma * np.sqrt(dt) * dW)
                if self.dec_pts:
                    # Decrement en points : retranche au NIVEAU, donc path-dependent
                    lev = np.maximum(lev * (Xn[:, 0] / X[:, 0]) - self.dec_pts * dt, 0.0)
                    X = Xn
                    shown = (lev / self.spot)[:, None]
                else:
                    X = Xn
                    shown = X
                pos = j + 1
                if pos in slot:
                    store[:, slot[pos], :] = shown
            # reference initiale : cours initial, ou moyenne des releves initiaux
            ref = np.ones((m, k)) if not init_cols else store[:, init_cols, :].mean(axis=1)
            for c, cols in enumerate(win_cols):
                lvl = store[:, cols, :].mean(axis=1) / ref            # (m, k) performances
                if self.aggregation == "worst":
                    perf = lvl.min(axis=1)
                elif self.aggregation == "best":
                    perf = lvl.max(axis=1)
                else:
                    perf = lvl @ self.w
                out[start:start + m, c] = self.spot * perf
        return out
