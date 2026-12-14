from dataclasses import dataclass, field
from typing import Optional, Dict, Literal, List, Tuple


# =========================
# Sous-jacent unique
# =========================
@dataclass
class Underlying:
    name: str                       # nom lisible (ex: "Euro Stoxx 50")
    ticker: str = ""                # ticker yfinance (ex: "^STOXX50E")
    initial_price: float = 100.0    # niveau de reference (base 100)


# =========================
# Coupon
# =========================
@dataclass
class Coupon:
    rate: float                                   # par constatation
    barrier: float = 0.70                         # ignoree si garanti
    memory: bool = False                          # INTERRUPTEUR memoire
    nature: Literal["conditional", "guaranteed", "accrued", "reserve"] = "conditional"  # INTERRUPTEUR nature
    # Taux ANNUEL du gain capitalise (nature "accrued") : le gain vaut annual_rate x temps ecoule.
    # None = ancien calcul (rate x nombre de constatations ecoulees), valable en frequence reguliere.
    annual_rate: Optional[float] = None
    # Barriere de coupon evolutive : perd `barrier_step` a chaque palier de `barrier_step_period` ans
    # (valeur NEGATIVE = barriere croissante, type escalier)
    barrier_step: float = 0.0
    barrier_step_period: float = 0.0
    # Sens de la condition : "above" (niveau >= barriere, cas actions) ou "below" (niveau <= seuil,
    # cas de nombreux produits de taux). Aucun effet tant que "above".
    direction: Literal["above", "below"] = "above"
    # Nombre de premieres constatations ou le coupon est verse sans condition (coupons garantis)
    guaranteed_periods: int = 0
    # CPN-13 : coupon INCONDITIONNEL verse en une seule fois a la sortie (rappel ou echeance),
    # en plus de tout le reste. 0 = aucun.
    exit_lump: float = 0.0
    # CPN-14 : le coupon conditionnel n'est observe qu'a partir de cette date (en annees).
    # Avant, il n'y a ni coupon, ni memoire. 0 = observe des la premiere constatation.
    first_obs_year: float = 0.0
    # CPN-15 : barriere de coupon date par date [(annee, niveau), ...]. La derniere ligne dont
    # l'annee est <= t s'applique. Remplace `barrier` et `barrier_step` quand elle est renseignee.
    barrier_schedule: Optional[List[Tuple[float, float]]] = None


# =========================
# Autocall
# =========================
@dataclass
class Autocall:
    enabled: bool = True
    barrier: float = 1.00                         # % du niveau initial
    first_call_year: float = 1.0                  # INTERRUPTEUR periode de non-rappel
    step_down: float = 0.0                        # INTERRUPTEUR step-down : points PAR PALIER
    step_period_years: float = 0.0                # duree d'un palier (1/12, 0.25, 0.5, 1.0)
                                                  # 0 = pente continue, step_down en pts/an (historique)
    # Table de barrieres date par date : [(annee, niveau), ...]. A une date t, la barriere est celle
    # de la derniere ligne dont l'annee est <= t (escalier, seuils croissants ou decroissants).
    barrier_schedule: Optional[List[Tuple[float, float]]] = None
    # Sens du rappel : "above" (niveau >= barriere) ou "below" (niveau <= seuil, produits de taux)
    direction: Literal["above", "below"] = "above"
    # Produit TARGET : rappel des que la somme des coupons mis en reserve atteint cette cible
    # (ex. 0.124 pour 12,40 %). Remplace la barriere de rappel. Avec nature "reserve".
    target_coupons: Optional[float] = None
    # CPN-16 : prime forfaitaire versee au rappel (ex. 0.02 pour 2 %), quelle que soit la date.
    exit_bonus: float = 0.0
    # Derniere date de rappel possible (en annees). None = jusqu'a l'echeance.
    # Ex. rappel de l'annee 1 a l'annee 5 sur un produit de 10 ans : 5.0
    last_call_year: Optional[float] = None
    # Si vrai, la prime REMPLACE le coupon de la date de sortie (sinon elle s'y ajoute).
    bonus_replaces_coupon: bool = False


# =========================
# Protection capital (europeenne)
# =========================
@dataclass
class CapitalProtection:
    barrier: float = 0.60                         # sous ce niveau a l'echeance : perte en capital
    european: bool = True
    # Barriere de VERSEMENT DU GAIN a l'echeance (produit "accrued" uniquement).
    # None = identique a la barriere de capital (comportement historique).
    # Entre `barrier` et `gain_barrier` : capital rembourse a 100 %, sans gain.
    gain_barrier: Optional[float] = None
    # Participation a la hausse au terme (0 = aucune) : rembourse 1 + participation x hausse,
    # plafonnee a `participation_cap` (ex. 0.5 = +50 % maximum). Si elle est active, le gain
    # capitalise n'est pas verse au terme : la participation le remplace.
    participation: float = 0.0
    participation_cap: Optional[float] = None
    # Plancher de remboursement sous la barriere : rembourse max(niveau, plancher) (ex. 0.80 = au minimum
    # 80 % du capital). None = perte proportionnelle sans plancher.
    loss_floor: Optional[float] = None
    # RMB-10 : prime a l'echeance par paliers [(barriere, prime), ...] : si le niveau final est
    # >= barriere (capital non perdu), la prime du palier le plus eleve atteint s'ajoute.
    final_bonus_tiers: Optional[List[Tuple[float, float]]] = None


# =========================
# Produit structure (SINGLE STOCK)
# =========================
@dataclass
class StructuredProduct:
    name: str = "autocall_single"
    maturity_years: float = 5.0
    underlying: Underlying = None
    frequency: Literal["daily","monthly","quarterly","semiannual","annual","custom"] = "annual"  # constatation
    custom_times: Optional[List[float]] = None    # dates en annees si frequency == "custom"
    start_date: str = ""                          # date de lancement (info / calendrier)
    coupon: Optional[Coupon] = None
    autocall: Optional[Autocall] = None
    capital: Optional[CapitalProtection] = None
    decrement: float = 0.0
    metadata: Dict = field(default_factory=dict)

    def summary(self) -> Dict:
        return {
            "name": self.name,
            "underlying": self.underlying.name if self.underlying else None,
            "ticker": self.underlying.ticker if self.underlying else None,
            "maturity_years": self.maturity_years,
            "frequency": self.frequency,
            "start_date": self.start_date,
            "coupon_rate": self.coupon.rate if self.coupon else None,
            "coupon_nature": self.coupon.nature if self.coupon else None,
            "coupon_memory": self.coupon.memory if self.coupon else None,
            "coupon_barrier": self.coupon.barrier if self.coupon else None,
            "autocall_barrier": self.autocall.barrier if self.autocall else None,
            "step_down": self.autocall.step_down if self.autocall else None,
            "first_call": self.autocall.first_call_year if self.autocall else None,
            "step_period_years": self.autocall.step_period_years if self.autocall else None,
            "barrier_schedule": self.autocall.barrier_schedule if self.autocall else None,
            "capital_barrier": self.capital.barrier if self.capital else None,
            "gain_barrier": self.capital.gain_barrier if self.capital else None,
            "participation": self.capital.participation if self.capital else None,
            "participation_cap": self.capital.participation_cap if self.capital else None,
            "loss_floor": self.capital.loss_floor if self.capital else None,
            "custom_times": self.custom_times,
            "decrement": self.decrement,
        }
