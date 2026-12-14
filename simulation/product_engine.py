import numpy as np
from core.calendar import Calendar
from core.product import StructuredProduct


class ProductEngine:
    """
    Autocall vectorise. Probas date par date + actualisation des flux.

    Le simulateur est injecte et doit exposer :
        .spot, .r, .simulate_paths(times, n_sims) -> ndarray (n_sims, len(times))
    MarketSimulator et BasketSimulator respectent ce contrat.

    TROIS NATURES DE COUPON
    -----------------------
    "guaranteed"  Coupon verse a chaque constatation, sans condition.

    "conditional" PHOENIX. Coupon verse a chaque constatation si le sous-jacent
                  est au-dessus de la barriere coupon. Avec effet memoire, les
                  coupons manques sont rattrapes a la premiere constatation
                  au-dessus de la barriere. Le coupon est encaisse en cours de
                  vie et reste acquis meme si le produit finit en perte.

    "accrued"     ATHENA. Rien n'est verse en cours de vie. Le coupon est
                  capitalise et n'est verse qu'a la SORTIE : rappel anticipe, ou
                  terme si le sous-jacent est au-dessus de la barriere de GAIN.
                  En cas de perte au terme, AUCUN coupon n'est verse.

                  A l'echeance, trois zones (barriere de capital K, barriere de
                  gain G, avec K <= G) :
                      niveau >= G        : capital + coupons capitalises
                      K <= niveau < G    : capital rembourse, sans gain
                      niveau < K         : perte en capital, sans coupon
                  Sans barriere de gain renseignee, G = K (comportement historique).

                  Ne pas simuler un Athena avec un Phoenix a barriere quasi nulle :
                  les trajectoires perdantes conserveraient les coupons encaisses
                  en route, ce qui transforme le pire scenario en gain. Sur un
                  8 ans a 11%, une trajectoire finissant a 40% ressortirait a 1,28
                  au lieu de 0,40.

    LE DECREMENT N'EST PLUS TRAITE ICI. Il est applique dans le simulateur, sur
    une grille fine et en points (voir simulation/basket.py).
    """

    def __init__(self, product: StructuredProduct, simulator):
        self.product = product
        self.simulator = simulator

    def run(self, calendar: Calendar, n_simulations: int = 20000):
        p = self.product
        times = calendar.times
        prices = self.simulator.simulate_paths(times, n_simulations)
        ratio = prices / self.simulator.spot
        r = self.simulator.r          # taux d'ACTUALISATION, distinct du drift

        n = n_simulations
        maturity = float(p.maturity_years)
        coup = p.coupon; auto = p.autocall; cap = p.capital
        first_call = auto.first_call_year if auto else 0.0
        accrued = bool(coup) and getattr(coup, "nature", "") == "accrued"
        ann_rate = getattr(coup, "annual_rate", None) if coup else None
        cb_step = float(getattr(coup, "barrier_step", 0.0) or 0.0) if coup else 0.0
        cb_period = float(getattr(coup, "barrier_step_period", 0.0) or 0.0) if coup else 0.0
        c_below = bool(coup) and getattr(coup, "direction", "above") == "below"
        a_below = bool(auto) and getattr(auto, "direction", "above") == "below"
        reserve = bool(coup) and getattr(coup, "nature", "") == "reserve"
        target = getattr(auto, "target_coupons", None) if auto else None
        n_guar = int(getattr(coup, "guaranteed_periods", 0) or 0) if coup else 0
        sched = sorted(auto.barrier_schedule) if (auto and getattr(auto, "barrier_schedule", None)) else None
        part = float(getattr(cap, "participation", 0.0) or 0.0) if cap else 0.0
        part_cap = getattr(cap, "participation_cap", None) if cap else None
        loss_floor = getattr(cap, "loss_floor", None) if cap else None
        lump = float(getattr(coup, "exit_lump", 0.0) or 0.0) if coup else 0.0
        first_obs = float(getattr(coup, "first_obs_year", 0.0) or 0.0) if coup else 0.0
        c_sched = sorted(coup.barrier_schedule) if (coup and getattr(coup, "barrier_schedule", None)) else None
        rec_bonus = float(getattr(auto, "exit_bonus", 0.0) or 0.0) if auto else 0.0
        bonus_repl = bool(getattr(auto, "bonus_replaces_coupon", False)) if auto else False
        last_call = getattr(auto, "last_call_year", None) if auto else None
        fb_tiers = sorted(getattr(cap, "final_bonus_tiers", None) or []) if cap else []

        status = np.empty(n, dtype=object)
        payoff = np.zeros(n)         # flux nominaux (non actualises)
        pv = np.zeros(n)             # flux ACTUALISES
        call_time = np.full(n, maturity)
        coupons = np.zeros(n)
        alive = np.ones(n, dtype=bool)
        memory_count = np.zeros(n, dtype=int)

        n_dates = len(calendar.events)
        prob_recall = np.zeros(n_dates)
        prob_below_coupon = np.zeros(n_dates)
        prob_below_capital = np.zeros(n_dates)
        prob_alive_before = np.zeros(n_dates)
        barrier_path = np.full(n_dates, np.nan)

        # Barriere de versement du gain a l'echeance (Athena). Par defaut : celle du capital.
        gain_bar = None
        if cap:
            gain_bar = getattr(cap, "gain_barrier", None)
            if gain_bar is None:
                gain_bar = cap.barrier
            gain_bar = max(float(gain_bar), cap.barrier)   # le gain ne peut pas commencer sous la perte

        for k, ev in enumerate(calendar.events):
            t = ev.time_year
            w = ratio[:, k]
            disc = np.exp(-r * t)
            n_periods = k + 1                       # constatations ecoulees
            # Gain capitalise : taux annuel x temps ecoule (valable aussi pour des dates irregulieres).
            # Sans taux annuel, ancien calcul : taux par periode x nombre de constatations.
            if accrued:
                acc = ann_rate * t if ann_rate is not None else coup.rate * n_periods
            else:
                acc = 0.0

            # Barriere de coupon, eventuellement evolutive (paliers)
            cbar_t = coup.barrier if coup else 0.0
            if coup and cb_step != 0 and cb_period > 0:
                cbar_t = max(coup.barrier - cb_step * float(np.floor(t / cb_period + 1e-6)), 0.0)
            if c_sched:
                for ts_, bs_ in c_sched:
                    if t >= ts_ - 1e-9:
                        cbar_t = float(bs_)
            obs_on = t >= first_obs - 1e-9           # CPN-14 : coupon observe a partir de cette date
            paid_now = np.zeros(n)                   # coupon verse CETTE date (pour la prime de remplacement)

            prob_alive_before[k] = alive.mean()
            if coup: prob_below_coupon[k] = float(np.mean((w > cbar_t) if c_below else (w < cbar_t)))
            if cap:  prob_below_capital[k] = float(np.mean(w < cap.barrier))

            # ---------------- COUPON en cours de vie ----------------
            if coup and reserve:
                # Coupons MIS EN RESERVE : garantis les premieres periodes, puis conditionnels.
                # Rien n'est verse en cours de vie, la reserve est payee a la sortie.
                ok_r = (w <= cbar_t) if c_below else (w >= cbar_t)
                add_r = alive & (ok_r if k >= n_guar else np.ones(n, dtype=bool))
                if not obs_on and k >= n_guar:
                    add_r = np.zeros(n, dtype=bool)
                coupons[add_r] += coup.rate
                paid_now[add_r] = coup.rate
            if coup and not accrued and not reserve:
                if coup.nature == "guaranteed" or k < n_guar:
                    coupons[alive] += coup.rate
                    pv[alive] += coup.rate * disc
                else:
                    ok_c = (w <= cbar_t) if c_below else (w >= cbar_t)
                    if not obs_on:
                        ok_c = np.zeros(n, dtype=bool)
                    hit = alive & ok_c
                    if coup.memory:
                        add = coup.rate * (1 + memory_count)
                        coupons[hit] += add[hit]
                        pv[hit] += add[hit] * disc
                        paid_now[hit] = add[hit]
                        memory_count[hit] = 0
                        if obs_on:
                            memory_count[alive & ~ok_c] += 1
                    else:
                        coupons[hit] += coup.rate
                        pv[hit] += coup.rate * disc
                        paid_now[hit] = coup.rate
            # En mode "accrued" on ne verse rien ici : le coupon est capitalise
            # et sera regle en une fois a la sortie, actualise a la bonne date.

            # ---------------- AUTOCALL ----------------
            if ev.is_autocall and (last_call is None or t <= float(last_call) + 1e-9 or ev.is_maturity):
                elapsed = t - first_call
                period = float(getattr(auto, "step_period_years", 0.0) or 0.0)
                if period > 0:
                    # Paliers : la barriere perd `step_down` points a chaque periode ecoulee
                    n_steps = float(np.floor(max(elapsed, 0.0) / period + 1e-6))
                    bar = max(auto.barrier - auto.step_down * n_steps, 0.0)
                else:
                    bar = max(auto.barrier - auto.step_down * elapsed, 0.0)
                if sched:
                    # Table date par date : la derniere ligne dont l'annee est <= t s'applique
                    for ts, bs in sched:
                        if t >= ts - 1e-9:
                            bar = float(bs)
                barrier_path[k] = bar
                if target is not None:
                    called = alive & (coupons >= float(target) - 1e-9)
                else:
                    called = alive & ((w <= bar) if a_below else (w >= bar))
                prob_recall[k] = called.mean()
                status[called] = "autocall"
                call_time[called] = t

                if accrued:
                    coupons[called] = acc
                    payoff[called] = 1.0 + acc
                    pv[called] += (1.0 + acc) * disc
                elif reserve:
                    payoff[called] = 1.0 + coupons[called]
                    pv[called] += (1.0 + coupons[called]) * disc
                else:
                    payoff[called] = 1.0 + coupons[called]
                    pv[called] += 1.0 * disc

                # CPN-16 : prime forfaitaire au rappel ; CPN-13 : coupon unique de sortie
                if rec_bonus > 0:
                    if bonus_repl and not accrued and not reserve:
                        coupons[called] -= paid_now[called]
                        payoff[called] -= paid_now[called]
                        pv[called] -= paid_now[called] * disc
                    payoff[called] += rec_bonus
                    pv[called] += rec_bonus * disc
                    coupons[called] += rec_bonus
                if lump > 0:
                    payoff[called] += lump
                    pv[called] += lump * disc
                    coupons[called] += lump

                alive[called] = False

            # ---------------- MATURITE ----------------
            if ev.is_maturity:
                wT = ratio[:, k]; surv = alive
                if cap:
                    protected = surv & (wT >= cap.barrier)
                    lost = surv & (wT < cap.barrier)
                else:
                    protected = surv; lost = np.zeros(n, dtype=bool)

                status[protected] = "maturity"
                status[lost] = "loss"

                if part > 0 and cap:
                    # Participation a la hausse + plancher eventuel. Elle REMPLACE le gain capitalise
                    # (Athena) et la reserve (Target) : seuls les coupons deja encaisses restent acquis.
                    gp = part * np.maximum(wT - 1.0, 0.0)
                    if part_cap is not None:
                        gp = np.minimum(gp, float(part_cap))
                    paid = np.zeros(n) if (accrued or reserve) else coupons     # deja encaisses (et actualises)
                    low = wT if loss_floor is None else np.maximum(wT, float(loss_floor))
                    payoff[protected] = 1.0 + gp[protected] + paid[protected]
                    pv[protected] += (1.0 + gp[protected]) * disc
                    coupons[protected] = paid[protected] + gp[protected]
                    coupons[lost] = paid[lost]
                    payoff[lost] = low[lost] + paid[lost]
                    pv[lost] += low[lost] * disc
                elif accrued:
                    # Gain verse seulement au-dessus de la barriere de gain ; entre les deux
                    # barrieres, le capital est rendu sans coupon.
                    g = protected if gain_bar is None else (protected & (wT >= gain_bar))
                    nogain = protected & ~g
                    coupons[g] = acc
                    payoff[g] = 1.0 + acc
                    pv[g] += (1.0 + acc) * disc
                    coupons[nogain] = 0.0
                    payoff[nogain] = 1.0
                    pv[nogain] += 1.0 * disc
                    # Perte au terme : le coupon capitalise n'est jamais verse.
                    coupons[lost] = 0.0
                    lowA = wT if loss_floor is None else np.maximum(wT, float(loss_floor))
                    payoff[lost] = lowA[lost]
                    pv[lost] += lowA[lost] * disc
                elif reserve:
                    # Reserve versee au terme si le capital est protege ; perdue sinon
                    payoff[protected] = 1.0 + coupons[protected]
                    pv[protected] += (1.0 + coupons[protected]) * disc
                    coupons[lost] = 0.0
                    lowR = wT if loss_floor is None else np.maximum(wT, float(loss_floor))
                    payoff[lost] = lowR[lost]
                    pv[lost] += lowR[lost] * disc
                else:
                    payoff[protected] = 1.0 + coupons[protected]
                    pv[protected] += 1.0 * disc
                    lowC = wT if loss_floor is None else np.maximum(wT, float(loss_floor))
                    payoff[lost] = lowC[lost] + coupons[lost]
                    pv[lost] += lowC[lost] * disc

                # RMB-10 : prime a l echeance par paliers (capital non perdu)
                if fb_tiers:
                    prime = np.zeros(n)
                    for bar_, pr_ in fb_tiers:
                        prime[wT >= bar_ - 1e-12] = pr_
                    gets = surv & (prime > 0) & (wT >= cap.barrier)
                    if bonus_repl and not accrued and not reserve:
                        coupons[gets] -= paid_now[gets]
                        payoff[gets] -= paid_now[gets]
                        pv[gets] -= paid_now[gets] * disc
                    payoff[gets] += prime[gets]
                    pv[gets] += prime[gets] * disc
                    coupons[gets] += prime[gets]
                if lump > 0:
                    payoff[surv] += lump
                    pv[surv] += lump * disc
                    coupons[surv] += lump

                alive[:] = False

        return {
            "status": status, "payoff": payoff, "pv": pv, "time": call_time, "coupon": coupons,
            "paths": prices, "ratio": ratio, "events": calendar.events,
            "prob_recall": prob_recall, "prob_below_coupon": prob_below_coupon,
            "prob_below_capital": prob_below_capital, "prob_alive_before": prob_alive_before,
            "barrier_path": barrier_path, "n_sims": n,
        }
