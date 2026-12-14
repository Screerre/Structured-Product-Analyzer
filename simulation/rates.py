"""
Simulateur d'un TAUX de reference (CMS 10 ans, TEC 10 ans, Euribor...).

Brique MOD-03 du registre. Modele gaussien a retour a la moyenne (Vasicek) applique
directement au taux de reference :

    dX = a (theta - X) dt + sigma dW

Solution exacte entre deux dates (pas de discretisation) :

    X(t+dt) = theta + (X(t) - theta) e^{-a dt} + sigma sqrt( (1 - e^{-2 a dt}) / (2 a) ) Z

Pourquoi ce modele : un taux n'est pas un cours. Il ne suit pas un mouvement brownien
geometrique (il peut etre proche de zero, il revient vers une moyenne). Le modele est
gaussien, donc le taux peut devenir negatif : acceptable pour un CMS 10 ans en zone euro,
a surveiller pour un taux court.

HONNETETE SUR LES DONNEES
  * `spot` (niveau actuel du taux de reference) doit etre SAISI par l'utilisateur.
  * `theta`, `a` et `sigma` sont des parametres de MODELE, a calibrer. Les valeurs par
    defaut ne sont pas une observation de marche.
  * L'actualisation utilise un taux plat `r` (simplification, signalee dans l'outil).

Interface compatible ProductEngine : .spot, .r, .simulate_paths(times, n) renvoie les
NIVEAUX de taux. Le moteur calcule ratio = niveau / spot, donc les seuils absolus (ex. 3 %)
sont convertis en ratio par `rate_to_ratio` au moment de construire le produit.
"""
from __future__ import annotations

import numpy as np


class RateSimulator:
    def __init__(self, spot: float, r: float, sigma: float = 0.009, mean_reversion: float = 0.15,
                 long_term: float | None = None, seed=None, drift: float | None = None):
        self.spot = float(spot)
        if self.spot <= 0:
            raise ValueError("Le niveau actuel du taux de reference doit etre positif (a saisir).")
        self.r = float(r)
        self.sigma = float(sigma)
        self.a = max(float(mean_reversion), 1e-8)
        self.theta = self.spot if long_term is None else float(long_term)
        self.rng = np.random.default_rng(seed)

    def simulate_paths(self, times, n_sims: int) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        dts = np.diff(np.concatenate([[0.0], times]))
        out = np.empty((n_sims, times.size))
        x = np.full(n_sims, self.spot)
        for j, dt in enumerate(dts):
            e = np.exp(-self.a * dt)
            sd = self.sigma * np.sqrt((1.0 - e * e) / (2.0 * self.a))
            x = self.theta + (x - self.theta) * e + sd * self.rng.standard_normal(n_sims)
            out[:, j] = x
        return out


def rate_to_ratio(level: float, spot: float) -> float:
    """Convertit un seuil absolu de taux en ratio du niveau initial (convention du moteur)."""
    return float(level) / float(spot)
