import numpy as np

# Au-dela de ce nombre de valeurs (trajectoires x dates), on simule par blocs et on stocke
# en float32 : une constatation quotidienne sur 12 ans pese sinon plusieurs centaines de Mo.
_BIG = 5_000_000
_BLOCK = 2_000


class MarketSimulator:
    """
    Simule N trajectoires d'UN sous-jacent par GBM, vectorise.
    Integre un taux de dividende continu q : le drift devient (mu - q - 0.5*sigma^2).

    IMPORTANT : `r` et `drift` sont deux choses distinctes.
      * r      sert a l'ACTUALISATION des flux (ProductEngine lit simulator.r)
      * drift  est le rendement attendu utilise dans la diffusion

    drift=None  -> mesure RISQUE-NEUTRE (drift = r). Correct pour calculer une
                   valeur actualisee, mais les probabilites qui en sortent sont
                   des probabilites risque-neutres, pessimistes par construction
                   puisqu'elles incorporent la prime de risque actions.
    drift=0.07  -> mesure REELLE. Correct pour les probabilites montrees a un
                   client, mais la valeur actualisee n'a alors plus de sens.

    Ne jamais melanger les deux lectures dans un meme tableau de synthese.
    """

    def __init__(self, spot: float, r: float, sigma: float, div_yield: float = 0.0,
                 seed=None, drift: float | None = None):
        self.spot = float(spot)
        self.r = float(r)                                    # actualisation
        self.sigma = float(sigma)
        self.q = float(div_yield)
        self.mu = float(r) if drift is None else float(drift)  # diffusion
        self.rng = np.random.default_rng(seed)

    def simulate_paths(self, times, n_sims: int) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        dts = np.diff(np.concatenate([[0.0], times]))
        drift = (self.mu - self.q - 0.5 * self.sigma ** 2) * dts
        vol_dt = self.sigma * np.sqrt(dts)[None, :]

        if n_sims * times.size <= _BIG:
            Z = self.rng.standard_normal((n_sims, len(times)))
            diff = vol_dt * Z
            log_cum = np.cumsum(drift[None, :] + diff, axis=1)
            return self.spot * np.exp(log_cum)

        # Gros volume (constatation quotidienne) : blocs de trajectoires, stockage float32
        out = np.empty((n_sims, times.size), dtype=np.float32)
        for a in range(0, n_sims, _BLOCK):
            m = min(_BLOCK, n_sims - a)
            Z = self.rng.standard_normal((m, len(times)))
            log_cum = np.cumsum(drift[None, :] + vol_dt * Z, axis=1)
            out[a:a + m] = self.spot * np.exp(log_cum)
        return out
