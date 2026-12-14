import re

import streamlit as st
import numpy as np
import pandas as pd
from datetime import date

from core.product import StructuredProduct, Underlying, Coupon, Autocall, CapitalProtection
from core.calendar import CalendarBuilder, FREQ_LABEL, FREQ_STEP
from simulation.product_engine import ProductEngine
from analytics.probabilities import ProbabilityAnalyzer
from market.data_provider import PRESET_TICKERS, correlation
from ui_underlying import underlying_form, build_simulator, LOOKBACKS
from brochure import brochure_uploader
from synthese import synthese_tab
from charts import (recall_chart, recall_compare_chart, outcomes_chart,
                    scenarios_chart, performance_chart, rolling_corr_chart)

st.set_page_config(page_title="Autocall Analyzer", layout="wide")
st.title("Autocall Analyzer")

PRESET_KEYS = list(PRESET_TICKERS.keys())

# Periodicite du step-down : la barriere de rappel perd X points a chaque periode
SD_PERIODS = {"Chaque mois": 1 / 12, "Chaque trimestre": 0.25, "Chaque semestre": 0.5, "Chaque année": 1.0}
SD_DEFAULT = "Chaque année"

NATURES = ["conditional", "accrued", "reserve", "guaranteed"]
NATURE_LABEL = {
    "conditional": "Phoenix (coupon conditionnel en cours de vie)",
    "accrued": "Athena (coupon capitalisé, versé à la sortie)",
    "reserve": "Mis en réserve (coupons versés à la sortie, type Target)",
    "guaranteed": "Garanti",
}

# Nombre de trajectoires fixe : le CGP n'a pas a le choisir
N_SIMS = 20000
# Constatation quotidienne : ~3 000 dates par trajectoire, on limite les trajectoires (memoire)
DAILY_SIMS = 10000

# Prime de risque actions retenue (CAPM, beta = 1 pour un indice large)
PRIME_RISQUE = 0.05

# Decrement en points : au-dela de ce taux annuel, la saisie est consideree comme une erreur
MAX_DEC_RATE = 0.15      # un décrément de 1 point sur une action à 13 EUR coûte déjà environ 8 % par an


# ==================================================================
# Helpers
# ==================================================================
def init_state(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return key


def field(container, label, key, default, step=1.0, disabled=False, min_value=None):
    """
    number_input a 2 decimales pilote UNIQUEMENT par session_state.

    Des qu'un widget a un `key`, Streamlit ignore l'argument `value=` aux reruns
    suivants : session_state fait autorite. On initialise donc la cle en amont.
    """
    init_state(key, float(default))
    return container.number_input(label, step=step, format="%.2f", key=key,
                                  disabled=disabled, min_value=min_value)


def keep(key, default):
    """
    Valeur d'un champ masque. Streamlit efface l'etat d'un widget qui n'est pas affiche :
    on relit la valeur et on la reecrit pour qu'elle survive tant que le champ est cache.
    """
    v = st.session_state.get(key, default)
    st.session_state[key] = v
    return v


def show_approx(prefix: str):
    """Rappelle, au-dessus des resultats, les regles du produit que le moteur approche."""
    a = st.session_state.get(f"{prefix}_assess")
    if a and a.get("approx"):
        st.warning("Résultat approximatif sur ces points :\n\n" + "\n".join(f"- {m}" for m in a["approx"]))


def expected_return(r: float, spec: dict | None = None):
    """
    Rendement attendu du sous-jacent sous la mesure reelle (CAPM) :
    taux sans risque + prime de risque actions, avec un beta de 1 (indice large).
    Calcule automatiquement, non modifiable.
    """
    if spec and spec.get("mode") == "rate":
        st.caption("Taux simulé par son modèle à retour à la moyenne : pas de prime de risque actions.")
        return None
    mu = r + PRIME_RISQUE
    st.metric("Rendement attendu du sous-jacent", f"{mu*100:.1f}% /an")
    st.caption(f"Taux sans risque {r*100:.1f}% + prime de risque actions {PRIME_RISQUE*100:.1f}%.")
    return mu


def outcome_shares(res):
    """Parts (rappele, terme sans perte, perte en capital), somme = 1."""
    stt = np.array([str(s) for s in res["status"]])
    return (float((stt == "autocall").mean()), float((stt == "maturity").mean()),
            float((stt == "loss").mean()))


# ==================================================================
# Formulaire produit
# ==================================================================
def _parse_dates(txt: str) -> list:
    """« 2 ; 4 » ou « 2 4 » -> [2.0, 4.0]. La virgule est un séparateur décimal (2,5 = 2.5)."""
    out = []
    for tok in re.split(r"[;\s]+", str(txt or "").strip()):
        tok = tok.strip().replace(",", ".").rstrip(".")
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError:
            return []
    return sorted(set(out))


def product_form(prefix: str, defaults: dict):
    """Formulaire produit. Retourne (product, spec, r, spot, name)."""
    ss = st.session_state
    st.markdown(f"#### {defaults['title']}")
    brochure_uploader(prefix)

    spec = underlying_form(prefix, default_vol=defaults["vol"])
    is_rate = spec.get("mode") == "rate"
    name = spec.get("name") or "Sous-jacent"
    fam = ss.get(f"{prefix}_fam") if ss.get(f"{prefix}_pdf_data") else None

    st.divider()
    c3, c4 = st.columns(2)
    if is_rate:
        lvl = field(c3, "Niveau actuel du taux (%)", f"{prefix}_ratelvl", 0.0, step=0.05, min_value=-1.0)
        spot = float(lvl)
        if spot <= 0:
            spec["ready"] = False
            spec["block_msg"] = ("Saisis le niveau actuel du taux de référence : l'outil ne le devine jamais "
                                 "et ne le remplit pas avec une valeur de marché.")
    else:
        spot = field(c3, "Niveau initial", f"{prefix}_spot", 100.0, step=1.0, min_value=0.01)
    r = field(c4, "Taux sans risque (%)", f"{prefix}_r_pct", 2.5, step=0.1) / 100.0

    # Decrement en POINTS : il est exprime dans l'unite de l'indice reel (50 points sur un indice
    # a 4 800 coutent environ 1 % par an, mais 50 % sur une base 100). On bloque tout calcul incoherent.
    _dp = float(spec.get("dec_pts", 0.0) or 0.0)
    if _dp > 0:
        real = field(st, "Niveau réel de l'indice (pour le décrément en points)", f"{prefix}_reallvl",
                     0.0, step=1.0, min_value=0.0)
        st.caption("À renseigner si le « Niveau initial » ci-dessus est en base 100 : le décrément est en "
                   "points de l'indice réel. Laisse 0 si le niveau initial est déjà le niveau réel.")
        base_lvl = real if real > 0 else spot
        dec_rate_y = _dp / base_lvl
        if dec_rate_y > MAX_DEC_RATE:
            msg = (f"Décrément incohérent : {_dp:g} points sur un indice à {base_lvl:g} représentent "
                   f"{dec_rate_y * 100:.0f} % par an. Renseigne le niveau réel de l'indice, ou vérifie le "
                   f"décrément lu dans la brochure.")
            st.error(msg)
            spec["ready"] = False
            spec["block_msg"] = msg
        else:
            if real > 0:
                spec["dec_pts"] = _dp * spot / real      # converti dans l'echelle du niveau initial
            st.caption(f"Décrément : {_dp:g} points sur {base_lvl:g}, soit {dec_rate_y * 100:.2f} % par an au départ.")
    _dr = float(spec.get("dec_rate", 0.0) or 0.0)
    if _dr > 0 and _dp <= 0:
        st.caption(f"Décrément appliqué : {_dr * 100:.2f} % par an (champ saisi en fraction : "
                   f"0,0316 pour 3,16 %).")

    # Produit hors perimetre : aucun calcul
    _assess = ss.get(f"{prefix}_assess")
    if _assess and _assess["level"] == "bloque":
        msg = "Produit non modélisé : " + " ".join(_assess["blocking"])
        spec["ready"] = False
        spec["block_msg"] = (spec.get("block_msg") + " " if spec.get("block_msg") else "") + msg

    # ---------------- Calendrier ----------------
    c5, c6 = st.columns(2)
    init_state(f"{prefix}_mat", float(defaults["maturity"]))
    maturity = c5.number_input("Maturité (ans)", step=0.25, format="%.2f", key=f"{prefix}_mat")
    init_state(f"{prefix}_freq", "annual")
    frequency = c6.selectbox("Constatation", list(FREQ_LABEL.keys()),
                             format_func=lambda k: FREQ_LABEL[k], key=f"{prefix}_freq")
    custom_times = None
    if frequency == "custom":
        init_state(f"{prefix}_dates_txt", "2 ; 4")
        txt = st.text_input("Dates de constatation (années, séparées par des points-virgules)",
                            key=f"{prefix}_dates_txt",
                            help="Ex. « 2 ; 4 » : rappel possible à 2 ans et 4 ans. L'échéance s'ajoute toute seule.")
        custom_times = [x for x in _parse_dates(txt) if 0 < x < float(maturity)]
        if not custom_times:
            spec["ready"] = False
            spec["block_msg"] = ((spec.get("block_msg") + " ") if spec.get("block_msg") else "") + \
                "Saisis au moins une date de constatation comprise entre 0 et la maturité."
    else:
        keep(f"{prefix}_dates_txt", "2 ; 4")
    start = st.date_input("Date de lancement", value=date.today(), key=f"{prefix}_start")

    if frequency == "custom":
        step = float(maturity) / (len(custom_times or []) + 1)      # pas moyen, pour un coupon par constatation
    else:
        step = FREQ_STEP[frequency]

    # ---------------- Coupon ----------------
    st.caption("Coupon")
    c7, c8 = st.columns(2)
    crate_annual = field(c7, "Coupon annuel (%)", f"{prefix}_cr_pct",
                         defaults["coupon"] * 100, step=0.25, min_value=0.0) / 100.0
    init_state(f"{prefix}_cnat", "conditional")
    cnat = c8.selectbox("Nature", NATURES, format_func=lambda x: NATURE_LABEL[x],
                        key=f"{prefix}_cnat")
    crate_period = crate_annual * step

    if cnat == "accrued":
        n_per = max(int(round(float(maturity) / step)), 1)
        st.caption(f"Athena : rien n'est versé en cours de vie. À la sortie, le porteur "
                   f"reçoit 100% + {crate_annual*100:g}% par année écoulée. "
                   f"Gain maximal au terme : {(1 + crate_annual*float(maturity))*100:.1f}%. "
                   f"En cas de perte au terme, aucun coupon n'est versé.")
    elif cnat == "reserve":
        st.caption(f"Coupons mis en réserve : {crate_period*100:.3f}% ajoutés à chaque constatation, versés à la "
                   f"sortie (rappel ou échéance).")
    elif frequency == "custom":
        st.caption(f"Dates précises : {crate_period*100:.3f}% par constatation (taux annuel x durée moyenne entre dates).")
    else:
        st.caption(f"Soit {crate_period*100:.3f}% versé à chaque constatation "
                   f"({FREQ_LABEL[frequency].lower()}, {round(1/step)}/an).")

    # Sens de la condition : « niveau >= seuil » (cas courant) ou « niveau <= seuil » (nombreux produits de taux)
    init_state(f"{prefix}_dir", "below" if is_rate else "above")
    if is_rate or ss.get(f"{prefix}_dir") == "below":
        direction = st.selectbox("Condition du coupon et du rappel", ["below", "above"],
                                 format_func=lambda k: "Taux ≤ seuil" if k == "below" else "Taux ≥ seuil",
                                 key=f"{prefix}_dir") if is_rate else \
            st.selectbox("Condition du coupon et du rappel", ["above", "below"],
                         format_func=lambda k: "Niveau ≥ seuil (cas courant)" if k == "above" else "Niveau ≤ seuil",
                         key=f"{prefix}_dir")
    else:
        direction = "above"
        keep(f"{prefix}_dir", "above")

    cbar_unit = "taux, %" if is_rate else "%"
    gnb = 0
    cbev, cbstep, cbper = False, 0.0, 0.0
    if cnat in ("conditional", "reserve"):
        c9, c10 = st.columns(2)
        if is_rate:
            cbar_abs = field(c9, f"Seuil coupon ({cbar_unit})", f"{prefix}_cbar_rate", 4.0, step=0.05)
            cbar = (cbar_abs / spot) if spot > 0 else 0.0
        else:
            cbar = field(c9, "Barr. coupon (%)", f"{prefix}_cbar_pct", 70.0, step=1.0,
                         min_value=0.0) / 100.0
        if cnat == "conditional":
            init_state(f"{prefix}_cmem", True)
            cmem = c10.checkbox("Mémoire", key=f"{prefix}_cmem")
        else:
            cmem = False
            keep(f"{prefix}_cmem", True)
        init_state(f"{prefix}_gnb", 0)
        gnb = int(st.number_input("Premiers coupons garantis (nombre de constatations)", min_value=0, step=1,
                                  key=f"{prefix}_gnb",
                                  help="Nombre de premières constatations dont le coupon est versé sans condition."))
        if not is_rate:
            init_state(f"{prefix}_cbev", False)
            cbev = st.checkbox("Barrière de coupon évolutive (escalier)", key=f"{prefix}_cbev")
            if cbev:
                d1, d2 = st.columns(2)
                cbstep = field(d1, "Variation par palier (points)", f"{prefix}_cbstep", 5.0, step=0.5) / 100.0
                init_state(f"{prefix}_cbper", SD_DEFAULT)
                cbper_lab = d2.selectbox("Périodicité", list(SD_PERIODS.keys()), key=f"{prefix}_cbper")
                cbper = SD_PERIODS[cbper_lab]
                st.caption("Valeur positive : la barrière baisse à chaque palier. Négative : elle monte (escalier).")
            else:
                keep(f"{prefix}_cbstep", 5.0)
                keep(f"{prefix}_cbper", SD_DEFAULT)
    else:
        # Coupon garanti ou capitalise : pas de barriere de coupon, de memoire ni de coupons garantis
        cbar = float(keep(f"{prefix}_cbar_pct", 70.0)) / 100.0
        keep(f"{prefix}_cbar_rate", 4.0)
        cmem = bool(keep(f"{prefix}_cmem", True))
        keep(f"{prefix}_gnb", 0)
        keep(f"{prefix}_cbev", False)
        keep(f"{prefix}_cbstep", 5.0)
        keep(f"{prefix}_cbper", SD_DEFAULT)

    # ---------------- Rappel ----------------
    st.caption("Rappel & protection")
    init_state(f"{prefix}_norec", False)
    norec = st.checkbox("Pas de rappel anticipé", key=f"{prefix}_norec",
                        help="Reverse convertible, produit à capital garanti sans rappel.")
    abar = 1.0
    fcall = float(maturity) + 1.0
    sd, sd_period, usd = 0.0, 0.0, False
    schedule = None
    target = None
    if not norec:
        tgt_allowed = cnat in ("reserve", "conditional")
        init_state(f"{prefix}_tgt_on", cnat == "reserve")
        tgt_on = tgt_allowed and st.checkbox("Rappel dès que la somme des coupons atteint une cible",
                                             key=f"{prefix}_tgt_on")
        if tgt_on:
            target = field(st, "Cible de coupons cumulés (%)", f"{prefix}_tgt_pct", 12.4, step=0.1,
                           min_value=0.1) / 100.0
        else:
            keep(f"{prefix}_tgt_pct", 12.4)
        c11, c12 = st.columns(2)
        if not tgt_on:
            if is_rate:
                lab = ("Seuil de rappel de l'émetteur (taux de marché ≤, %)" if fam == "rappel_emetteur"
                       else f"Seuil de rappel ({cbar_unit})")
                abar_abs = field(c11, lab, f"{prefix}_abar_rate", 4.0, step=0.05)
                abar = (abar_abs / spot) if spot > 0 else 1.0
                keep(f"{prefix}_abar_pct", 100.0)
            else:
                abar = field(c11, "Barr. rappel (%)", f"{prefix}_abar_pct", 100.0, step=1.0,
                             min_value=0.0) / 100.0
                keep(f"{prefix}_abar_rate", 4.0)
        init_state(f"{prefix}_fc", 1.0)
        fcall = c12.number_input("1re constat. (an)", step=0.25, format="%.2f", key=f"{prefix}_fc")
        if not tgt_on and not is_rate:
            c13, c14 = st.columns(2)
            init_state(f"{prefix}_sched_on", False)
            by_date = c13.checkbox("Barrières de rappel date par date", key=f"{prefix}_sched_on")
            if by_date:
                init_state(f"{prefix}_sched_df", pd.DataFrame({"À partir de l'année": [1.0, 3.0],
                                                                "Barrière de rappel (%)": [100.0, 90.0]}))
                ed = st.data_editor(ss[f"{prefix}_sched_df"], num_rows="dynamic", use_container_width=True,
                                    key=f"{prefix}_sched_ed")
                ss[f"{prefix}_sched_df"] = ed
                rows = []
                for a_, p_ in zip(pd.to_numeric(ed.iloc[:, 0], errors="coerce"),
                                  pd.to_numeric(ed.iloc[:, 1], errors="coerce")):
                    if pd.notna(a_) and pd.notna(p_):
                        rows.append((float(a_), float(p_) / 100.0))
                schedule = sorted(rows) or None
                st.caption("À chaque date, la barrière appliquée est celle de la dernière ligne dont l'année "
                           "est atteinte.")
            else:
                keep(f"{prefix}_sched_df", pd.DataFrame({"À partir de l'année": [1.0, 3.0],
                                                         "Barrière de rappel (%)": [100.0, 90.0]}))
                init_state(f"{prefix}_usd", bool(defaults["stepdown"]))
                usd = c14.checkbox("Step-down", key=f"{prefix}_usd")
                if usd:
                    sd = field(st, "Step-down (points par palier)", f"{prefix}_sd_pct", 5.0, step=0.5,
                               min_value=0.0) / 100.0
                    init_state(f"{prefix}_sdper", SD_DEFAULT)
                    sd_label = st.selectbox("Périodicité du step-down", list(SD_PERIODS.keys()),
                                            key=f"{prefix}_sdper",
                                            help="Fréquence à laquelle la barrière de rappel baisse du montant ci-dessus.")
                    sd_period = SD_PERIODS[sd_label]
                    st.caption(f"La barrière de rappel perd {sd * 100:g} points {sd_label.lower()}, "
                               f"soit {sd * 100 / sd_period:g} points par an.")
                else:
                    keep(f"{prefix}_sd_pct", 5.0)
                    keep(f"{prefix}_sdper", SD_DEFAULT)
        else:
            keep(f"{prefix}_sched_on", False)
            keep(f"{prefix}_usd", bool(defaults["stepdown"]))
            keep(f"{prefix}_sd_pct", 5.0)
            keep(f"{prefix}_sdper", SD_DEFAULT)
    else:
        for k_, v_ in ((f"{prefix}_tgt_on", False), (f"{prefix}_tgt_pct", 12.4), (f"{prefix}_abar_pct", 100.0),
                       (f"{prefix}_abar_rate", 4.0), (f"{prefix}_fc", 1.0), (f"{prefix}_sched_on", False),
                       (f"{prefix}_usd", bool(defaults["stepdown"])), (f"{prefix}_sd_pct", 5.0),
                       (f"{prefix}_sdper", SD_DEFAULT)):
            keep(k_, v_)
        st.caption("Aucun rappel anticipé : le produit va à l'échéance.")

    # ---------------- Capital ----------------
    gain_bar = None
    part, part_cap, floor = 0.0, None, None
    if is_rate:
        # Produit de taux : capital garanti a l'echeance (les produits avec perte en capital ne sont pas geres)
        kbar = 0.0
        for k_, v_ in ((f"{prefix}_kon", True), (f"{prefix}_kbar_pct", 60.0), (f"{prefix}_gon", False),
                       (f"{prefix}_gbar_pct", 100.0), (f"{prefix}_floor_on", False), (f"{prefix}_floor_pct", 80.0),
                       (f"{prefix}_part_on", False), (f"{prefix}_part_pct", 100.0), (f"{prefix}_pcap_on", False),
                       (f"{prefix}_pcap_pct", 50.0)):
            keep(k_, v_)
        st.caption("Produit de taux : capital remboursé à l'échéance quel que soit le niveau du taux.")
    else:
        init_state(f"{prefix}_kon", True)
        kon = st.checkbox("Protection du capital", key=f"{prefix}_kon")
        if kon:
            kbar = field(st, "Barr. protection capital (%)", f"{prefix}_kbar_pct", 60.0, step=1.0,
                         min_value=0.0) / 100.0
        else:
            keep(f"{prefix}_kbar_pct", 60.0)
            kbar = 1.0
            st.caption("Sans protection : toute baisse du sous-jacent à l'échéance est supportée par le porteur.")

        # Plancher de remboursement
        init_state(f"{prefix}_floor_on", False)
        if st.checkbox("Remboursement minimal à l'échéance (plancher)", key=f"{prefix}_floor_on",
                       help="Ex. 80 % : la perte en capital est limitée à 20 % quelle que soit la baisse."):
            floor = field(st, "Remboursement minimal (%)", f"{prefix}_floor_pct", 80.0, step=1.0,
                          min_value=0.0) / 100.0
        else:
            keep(f"{prefix}_floor_pct", 80.0)

        # Participation a la hausse
        init_state(f"{prefix}_part_on", False)
        if st.checkbox("Participation à la hausse à l'échéance", key=f"{prefix}_part_on"):
            part = field(st, "Taux de participation (%)", f"{prefix}_part_pct", 100.0, step=5.0,
                         min_value=0.0) / 100.0
            init_state(f"{prefix}_pcap_on", False)
            if st.checkbox("Plafonner le gain de la participation", key=f"{prefix}_pcap_on"):
                part_cap = field(st, "Gain maximal de la participation (%)", f"{prefix}_pcap_pct", 50.0, step=5.0,
                                 min_value=0.0) / 100.0
            else:
                keep(f"{prefix}_pcap_pct", 50.0)
            st.caption("À l'échéance, la participation remplace le gain capitalisé ou la réserve de coupons.")
        else:
            keep(f"{prefix}_part_pct", 100.0)
            keep(f"{prefix}_pcap_on", False)
            keep(f"{prefix}_pcap_pct", 50.0)

        # Barriere de versement du gain a l'echeance (Athena) : distincte de la barriere de perte
        if kon and cnat == "accrued":
            init_state(f"{prefix}_gon", False)
            gon = st.checkbox("Barrière de gain distincte de la barrière de perte", key=f"{prefix}_gon")
            if gon:
                gbar = field(st, "Barr. versement du gain à l'échéance (%)", f"{prefix}_gbar_pct", 100.0,
                             step=1.0, min_value=0.0) / 100.0
                if gbar < kbar:
                    st.caption(f"Cette barrière est ramenée à {kbar * 100:g} %, le gain ne peut pas commencer "
                               f"sous la barrière de perte.")
                else:
                    gain_bar = gbar
                    st.caption(f"À l'échéance : sous {kbar * 100:g} % perte en capital ; entre {kbar * 100:g} % et "
                               f"{gbar * 100:g} % capital rendu sans gain ; à partir de {gbar * 100:g} % capital + gain.")
            else:
                keep(f"{prefix}_gbar_pct", 100.0)
        else:
            keep(f"{prefix}_gon", False)
            keep(f"{prefix}_gbar_pct", 100.0)

    # Particularites lues dans la brochure (coupon unique, coupon observe plus tard, barriere de coupon
    # par date, primes). Aucune n'existe pour un produit saisi a la main.
    x = ss.get(f"{prefix}_x") or {}
    unit = (1.0 / spot) if (is_rate and spot > 0) else 0.01
    c_sched = [(a_, p_ * unit) for a_, p_ in x["c_sched"]] if x.get("c_sched") else None
    if x:
        lines = []
        if x.get("lump"): lines.append(f"coupon unique de {x['lump'] * 100:g} % versé à la sortie")
        if x.get("first_obs"): lines.append(f"coupon observé à partir de l'année {x['first_obs']:g}")
        if c_sched: lines.append(f"barrière de coupon par date ({len(c_sched)} paliers)")
        if x.get("rec_bonus"): lines.append(f"prime de {x['rec_bonus'] * 100:g} % au remboursement anticipé"
                                           + (" (remplace le coupon)" if x.get("bonus_repl") else ""))
        if x.get("last_call"): lines.append(f"rappel possible jusqu'à l'année {x['last_call']:g} seulement")
        if x.get("fb"): lines.append(f"prime de {x['fb'][0][1] * 100:g} % à l'échéance au-dessus de {x['fb'][0][0] * 100:g} %")
        if lines:
            st.caption("Particularités lues dans la brochure et appliquées au calcul : " + " ; ".join(lines) + ".")

    product = StructuredProduct(
        name=f"Produit {name}", maturity_years=float(maturity),
        underlying=Underlying(name, spec.get("ticker", ""), spot),
        frequency=frequency, custom_times=custom_times, start_date=start.isoformat(),
        coupon=Coupon(crate_period, cbar, cmem, cnat,
                      annual_rate=(crate_annual if cnat == "accrued" else None),
                      barrier_step=(cbstep if cbev else 0.0), barrier_step_period=(cbper if cbev else 0.0),
                      direction=direction, guaranteed_periods=gnb,
                      exit_lump=float(x.get("lump", 0.0)), first_obs_year=float(x.get("first_obs", 0.0)),
                      barrier_schedule=c_sched),
        autocall=Autocall(True, abar, fcall, sd if usd else 0.0, sd_period if usd else 0.0,
                          ([(a_, p_) for a_, p_ in schedule] if schedule else None), direction, target,
                          exit_bonus=float(x.get("rec_bonus", 0.0)),
                          bonus_replaces_coupon=bool(x.get("bonus_repl", False)),
                          last_call_year=x.get("last_call")),
        capital=CapitalProtection(kbar, True, gain_bar, part, part_cap, floor,
                                  final_bonus_tiers=(x.get("fb") or None)),
    )
    return product, spec, r, spot, name


def run_product(product, spec, r, spot, n_sims, seed=None, drift=None):
    cal = CalendarBuilder().build(product)
    sim = build_simulator(spec, spot=spot, r=r, seed=seed, drift=drift)
    res = ProductEngine(product, sim).run(cal, n_simulations=n_sims)
    return cal, res, ProbabilityAnalyzer().analyze(res)


def mc_error(p: float, n: int) -> float:
    """Demi-largeur de l'intervalle de confiance a 95% d'une proportion simulee."""
    return 1.96 * float(np.sqrt(max(p * (1 - p), 0.0) / n))


# ============================================================
# ONGLETS
# ============================================================
tab_one, tab_cmp, tab_corr, tab_syn = st.tabs(
    ["Analyse d'un produit", "Comparer 2 produits", "Corrélation", "Synthèse"])

# ----- ONGLET 1 -----
with tab_one:
    prod, spec, r, spot, name = product_form("S", dict(title="Produit", vol=0.20, maturity=8.0,
                                                       coupon=0.06, stepdown=True))
    n_sims = DAILY_SIMS if prod.frequency == "daily" else N_SIMS
    drift = expected_return(r, spec)

    if not spec.get("ready", True):
        st.warning(spec.get("block_msg") or "Calibre d'abord le sous-jacent.")
    elif st.button("Lancer l'analyse", type="primary", key="run_single"):
        with st.spinner("Simulation..."):
            cal, res, stats = run_product(prod, spec, r, spot, int(n_sims),
                                          seed=42, drift=drift)
        an = ProbabilityAnalyzer()
        n = int(n_sims)

        show_approx("S")
        s1, s2, s3 = st.tabs(["Synthèse", "Probas par date", "Graphiques"])
        with s1:
            c = st.columns(4)
            pa = stats['prob_autocall']; pl = stats['prob_loss']; pm = stats['prob_maturity']
            c[0].metric("Proba de rappel", f"{pa*100:.1f}%",
                        f"± {mc_error(pa, n)*100:.2f} pt", delta_color="off")
            c[1].metric("Proba de perte", f"{pl*100:.1f}%",
                        f"± {mc_error(pl, n)*100:.2f} pt", delta_color="off")
            c[2].metric("Va au terme", f"{pm*100:.1f}%",
                        f"± {mc_error(pm, n)*100:.2f} pt", delta_color="off")
            c[3].metric("Durée de vie", f"{stats['expected_life']:.2f} ans")
            c2 = st.columns(3)
            c2[0].metric("Coupons moyens", f"{stats['avg_coupon']:.3f}")
            c2[1].metric("Rendt annualisé", f"{stats['ann_return_mean']*100:+.2f}%")
            c2[2].metric("Pire 5% payoff", f"{stats['p5_payoff']:.3f}")


        with s2:
            st.markdown("**Probabilité de rappel cumulée**")
            try:
                df = an.per_date_table(res, start_date=prod.start_date)
                cols = [c for c in ["Échéance", "Date", "Rappel cumulé"] if c in df.columns]
                df = df[cols]
            except Exception:
                # Repli (ex. dates de constatation précises) : table construite à partir des résultats
                t_ = np.asarray(cal.times, dtype=float)
                d0_ = pd.Timestamp(prod.start_date) if prod.start_date else pd.Timestamp.today()
                df = pd.DataFrame({
                    "Échéance": [f"{x:g} an" for x in t_],
                    "Date": [(d0_ + pd.Timedelta(days=int(round(x * 365.25)))).strftime("%d/%m/%Y") for x in t_],
                    "Rappel cumulé": [f"{v:.1f}%" for v in np.cumsum(res["prob_recall"]) * 100]})
            if len(df) > 400:            # constatation quotidienne : une ligne par mois de bourse
                df = df.iloc[20::21]
            st.dataframe(df, use_container_width=True, hide_index=True,
                         height=min(560, 40 + 35 * len(df)))
            st.download_button("CSV", df.to_csv(index=False).encode("utf-8"),
                               "probas.csv", "text/csv")
        with s3:
            p_rap, p_ter, p_per = outcome_shares(res)
            st.plotly_chart(outcomes_chart([("Produit", p_rap, p_ter, p_per)]),
                            use_container_width=True)
            cum = np.cumsum(res["prob_recall"]) * 100
            st.plotly_chart(recall_chart(np.asarray(cal.times), cum),
                            use_container_width=True)
            st.plotly_chart(
                scenarios_chart(cal.times, res["paths"], spot, res.get("barrier_path"),
                                prod.autocall.barrier, prod.capital.barrier),
                use_container_width=True)

# ----- ONGLET 2 -----
with tab_cmp:
    st.markdown("Configure deux produits et compare-les côte à côte.")

    colA, colB = st.columns(2)
    with colA:
        pA, specA, rA, spA, nA = product_form("A", dict(title="Produit A", vol=0.20,
                                                        maturity=8.0, coupon=0.06, stepdown=True))
        driftA = expected_return(rA, specA)
    with colB:
        pB, specB, rB, spB, nB = product_form("B", dict(title="Produit B", vol=0.22,
                                                        maturity=6.0, coupon=0.05, stepdown=False))
        driftB = expected_return(rB, specB)

    if not (specA.get("ready", True) and specB.get("ready", True)):
        _m = [f"Produit {k} : {sp['block_msg']}" for k, sp in (("A", specA), ("B", specB))
              if not sp.get("ready", True) and sp.get("block_msg")]
        st.warning(" ".join(_m) or "Calibre les deux sous-jacents.")
    elif st.button("Comparer", type="primary", key="run_cmp"):
        with st.spinner("Simulation..."):
            # Meme graine pour A et B : l'ecart mesure vient des parametres, pas du bruit.
            nA = DAILY_SIMS if pA.frequency == "daily" else N_SIMS
            nB = DAILY_SIMS if pB.frequency == "daily" else N_SIMS
            calA, resA, stA = run_product(pA, specA, rA, spA, nA, seed=42, drift=driftA)
            calB, resB, stB = run_product(pB, specB, rB, spB, nB, seed=42, drift=driftB)

        show_approx("A")
        show_approx("B")
        rows = [
            ("Proba de rappel", f"{stA['prob_autocall']*100:.1f}%", f"{stB['prob_autocall']*100:.1f}%"),
            ("Proba de perte", f"{stA['prob_loss']*100:.1f}%", f"{stB['prob_loss']*100:.1f}%"),
            ("Va au terme", f"{stA['prob_maturity']*100:.1f}%", f"{stB['prob_maturity']*100:.1f}%"),
            ("Durée de vie espérée", f"{stA['expected_life']:.2f} ans", f"{stB['expected_life']:.2f} ans"),
            ("Rendt annualisé", f"{stA['ann_return_mean']*100:+.2f}%", f"{stB['ann_return_mean']*100:+.2f}%"),
            ("Pire 5% (payoff)", f"{stA['p5_payoff']:.3f}", f"{stB['p5_payoff']:.3f}"),
            ("Coupons moyens", f"{stA['avg_coupon']:.3f}", f"{stB['avg_coupon']:.3f}"),
        ]
        dfc = pd.DataFrame(rows, columns=["Critere", f"A - {pA.name}", f"B - {pB.name}"])
        st.dataframe(dfc, use_container_width=True, hide_index=True)

        lab_a = f"A - {pA.name}"
        lab_b = f"B - {pB.name}"
        st.plotly_chart(
            outcomes_chart([(lab_a, *outcome_shares(resA)), (lab_b, *outcome_shares(resB))]),
            use_container_width=True)
        st.plotly_chart(
            recall_compare_chart(np.asarray(calA.times), np.cumsum(resA["prob_recall"]) * 100, lab_a,
                                 np.asarray(calB.times), np.cumsum(resB["prob_recall"]) * 100, lab_b),
            use_container_width=True)

# ----- ONGLET 3 : CORRELATION -----
with tab_corr:
    st.markdown("Corrélation **historique** des rendements quotidiens entre deux sous-jacents.")

    def _on_corr_preset(slot: str):
        p = st.session_state[f"corr_p{slot}"]
        if PRESET_TICKERS.get(p):
            st.session_state[f"corr_t{slot}"] = PRESET_TICKERS[p]

    init_state("corr_p1", PRESET_KEYS[0])
    init_state("corr_t1", PRESET_TICKERS[st.session_state["corr_p1"]])
    init_state("corr_p2", PRESET_KEYS[1])
    init_state("corr_t2", PRESET_TICKERS[st.session_state["corr_p2"]])

    cc1, cc2, cc3 = st.columns(3)
    cc1.selectbox("Sous-jacent 1", PRESET_KEYS, key="corr_p1",
                  on_change=_on_corr_preset, args=("1",))
    t1 = cc1.text_input("Ticker 1", key="corr_t1")
    cc2.selectbox("Sous-jacent 2", PRESET_KEYS, key="corr_p2",
                  on_change=_on_corr_preset, args=("2",))
    t2 = cc2.text_input("Ticker 2", key="corr_t2")
    win_c = cc3.selectbox("Fenetre", list(LOOKBACKS.keys()), index=1, key="corr_win")

    if st.button("Calculer la corrélation", type="primary", key="run_corr"):
        if t1.strip() and t2.strip():
            with st.spinner("Téléchargement des deux historiques..."):
                corr, info, rr = correlation(t1.strip(), t2.strip(), LOOKBACKS[win_c])
            if corr is not None:
                a = rr.iloc[:, 0].to_numpy(); b = rr.iloc[:, 1].to_numpy()
                beta, alpha = np.polyfit(a, b, 1)
                r2 = corr ** 2
                vol_a = float(np.std(a) * np.sqrt(252))
                vol_b = float(np.std(b) * np.sqrt(252))
                cov_ann = float(np.cov(a, b)[0, 1] * 252)

                m = st.columns(4)
                m[0].metric("Corrélation (Pearson)", f"{corr:+.3f}")
                m[1].metric("R2", f"{r2:.3f}")
                m[2].metric("Beta (2 sur 1)", f"{beta:+.3f}")
                m[3].metric("Alpha annualisé", f"{alpha*252*100:+.2f}%")
                m2 = st.columns(4)
                m2[0].metric(f"Vol annualisée {t1}", f"{vol_a*100:.1f}%")
                m2[1].metric(f"Vol annualisée {t2}", f"{vol_b*100:.1f}%")
                m2[2].metric("Covariance annualisée", f"{cov_ann:.4f}")
                m2[3].metric("Jours communs", f"{len(rr)}")
                st.success(info)

                lvl = "faible" if abs(corr) < 0.3 else ("modérée" if abs(corr) < 0.7 else "forte")
                st.caption(
                    f"Corrélation {lvl}. Pour un worst-of, plus la corrélation est faible, "
                    f"plus le coupon offert est élevé (le client vend de la corrélation). "
                    f"La courbe glissante ci-dessous montre que ce chiffre varie dans le temps "
                    f"et qu'il monte vers 1 dans les phases de stress.")

                lvl_a = 100 * np.exp(np.cumsum(a))
                lvl_b = 100 * np.exp(np.cumsum(b))
                roll = rr.iloc[:, 0].rolling(60).corr(rr.iloc[:, 1]).dropna()
                g1, g2 = st.columns(2)
                g1.plotly_chart(performance_chart(list(rr.index), lvl_a, lvl_b, t1, t2),
                                use_container_width=True)
                if len(roll) > 1:
                    g2.plotly_chart(rolling_corr_chart(list(roll.index), roll.to_numpy(), corr),
                                    use_container_width=True)
            else:
                st.warning(info)
        else:
            st.warning("Renseigne les deux tickers.")

# ----- ONGLET 4 : SYNTHESE -----
with tab_syn:
    synthese_tab()
