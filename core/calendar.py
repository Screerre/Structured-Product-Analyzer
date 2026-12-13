from dataclasses import dataclass
from typing import List
from core.product import StructuredProduct

# 252 jours de bourse par an : la constatation quotidienne observe chaque jour ouvre
FREQ_STEP = {"daily": 1/252, "monthly": 1/12, "quarterly": 0.25, "semiannual": 0.5, "annual": 1.0}
FREQ_LABEL = {"daily": "Quotidienne", "monthly": "Mensuelle", "quarterly": "Trimestrielle",
              "semiannual": "Semestrielle", "annual": "Annuelle", "custom": "Dates précises"}


@dataclass
class Event:
    index: int            # numero de constatation (1..N)
    time_year: float      # instant en annees
    is_autocall: bool     # rappel observable a cette date ?
    is_maturity: bool


@dataclass
class Calendar:
    events: List[Event]

    @property
    def times(self):
        return [e.time_year for e in self.events]


class CalendarBuilder:
    def build(self, product: StructuredProduct) -> Calendar:
        maturity = float(product.maturity_years)
        first_call = product.autocall.first_call_year if product.autocall else 0.0

        times = []
        if product.frequency == "custom":
            # dates precises (ex. rappel a 2 ans et 4 ans) : liste saisie, maturite ajoutee
            times = sorted({round(float(x), 6) for x in (product.custom_times or [])
                            if 0 < float(x) < maturity - 1e-9})
        else:
            step = FREQ_STEP[product.frequency]
            # grille reguliere jusqu'a maturite incluse (index entier : pas de derive en quotidien)
            i = 1
            t = round(i * step, 6)
            while t < maturity - 1e-9:
                times.append(t)
                i += 1
                t = round(i * step, 6)
        times.append(maturity)

        events = []
        for i, t in enumerate(times, start=1):
            is_mat = abs(t - maturity) < 1e-9
            is_auto = bool(product.autocall and product.autocall.enabled and t >= first_call and not is_mat)
            events.append(Event(i, t, is_auto, is_mat))
        return Calendar(events)
