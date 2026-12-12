import streamlit as st
import numpy as np
import pandas as pd
from datetime import date, timedelta

from core.product import StructuredProduct, Underlying, Coupon, Autocall, CapitalProtection
from core.calendar import CalendarBuilder, FREQ_LABEL, FREQ_STEP
from simulation.product_engine import ProductEngine
from analytics.probabilities import ProbabilityAnalyzer
from market.data_provider import PRESET_TICKERS, correlation
from ui_underlying import underlying_form, build_simulator, LOOKBACKS
from brochure import brochure_uploader
from synthese import synthese_tab
from pdf_report import generate_pdf, DEFAULT_BRAND
from charts import (recall_chart, recall_compare_chart, outcomes_chart,
                    scenarios_chart, performance_chart, rolling_corr_chart)

st.set_page_config(page_title="Autocall Analyzer", layout="wide")
st.title("Autocall Analyzer")

PRESET_KEYS = list(PRESET_TICKERS.keys())

NATURES = ["conditional", "accrued", "guaranteed"]
NATURE_LABEL = {
    "conditional": "Phoenix (coupon conditionnel en cours de vie)",
    "accrued": "Athena (coupon capitalisé, versé à la sortie)",
    "guaranteed": "Garanti",
}

# Nombre de trajectoires fixe : le CGP n'a pas a le choisir
N_SIMS = 20000

# Prime de risque actions retenue (CAPM, beta = 1 pour un indice large)
PRIME_RISQUE = 0.05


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


def expected_return(r: float) -> float:
    """
    Rendement attendu du sous-jacent sous la mesure reelle (CAPM) :
    taux sans risque + prime de risque actions, avec un beta de 1 (indice large).
    Calcule automatiquement, non modifiable.
    """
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
# Rapport PDF
# ==================================================================
NATURE_COURT = {"conditional": "Phoenix, coupon conditionnel",
                "accrued": "Athena, coupon capitalisé",
                "guaranteed": "Coupon garanti"}


def pdf_branding():
    """Champs du cabinet (nom, ORIAS, couleur, logo). A placer AVANT le bouton d'analyse."""
    with st.expander("Rapport PDF : personnalisation (cabinet, logo, couleur)"):
        c1, c2 = st.columns(2)
        cab = c1.text_input("Nom du cabinet", key="pdf_cab")
        ori = c2.text_input("N° ORIAS", key="pdf_orias")
        c3, c4 = st.columns(2)
        cli = c3.text_input("Client (facultatif)", key="pdf_client")
        init_state("pdf_color", DEFAULT_BRAND)
        col = c4.color_picker("Couleur du cabinet", key="pdf_color")
        logo = st.file_uploader("Logo du cabinet (PNG ou JPG, facultatif)", type=["png", "jpg", "jpeg"],
                                key="pdf_logo")
        st.caption("Ces informations ne sont pas conservées : elles sont à ressaisir à chaque session.")
    return {"cabinet": cab, "orias": ori, "client": cli, "couleur": col,
            "logo": logo.getvalue() if logo is not None else None}


def build_pdf_data(prod, spec, r, spot, drift, cal, res, stats, n, prefix="S"):
    """Rassemble les resultats et les parametres du formulaire dans le dict attendu par generate_pdf."""
    ss = st.session_state
    start = date.fromisoformat(prod.start_date)
    times = np.asarray(cal.times, dtype=float)
    prob_recall = np.asarray(res["prob_recall"], dtype=float)
    cum = np.cumsum(prob_recall) * 100
    dates = [(float(t), (start + timedelta(days=int(round(t * 365.25)))).strftime("%d/%m/%Y"), float(c))
             for t, c in zip(times, cum)]

    def pct(v, nd=2):
        return f"{float(v):.{nd}f}".replace(".", ",") + "\u00a0%"

    nat = ss.get(f"{prefix}_cnat", "conditional")
    kon = bool(ss.get(f"{prefix}_kon", True))
    usd = bool(ss.get(f"{prefix}_usd", False))
    carac = [("Nature du coupon", NATURE_LABEL.get(nat, nat).split(" (")[0]),
             ("Coupon annuel", pct(ss.get(f"{prefix}_cr_pct", 0.0))),
             ("Constatation", FREQ_LABEL[ss.get(f"{prefix}_freq")] if ss.get(f"{prefix}_freq") in FREQ_LABEL else "")]
    if nat == "conditional":
        carac += [("Barrière de coupon", pct(ss.get(f"{prefix}_cbar_pct", 0.0), 0)),
                  ("Effet mémoire", "Oui" if ss.get(f"{prefix}_cmem", True) else "Non")]
    carac += [("Barrière de rappel", pct(ss.get(f"{prefix}_abar_pct", 100.0), 0)),
              ("Première constatation de rappel", f"{float(ss.get(f'{prefix}_fc', 1.0)):.2f} an".replace(".", ",")),
              ("Step-down", (f"{float(ss.get(f'{prefix}_sd_pct', 0.0)):.1f} pts par an".replace(".", ",")
                             if usd else "Non")),
              ("Protection du capital",
               (f"Oui, barrière à {float(ss.get(f'{prefix}_kbar_pct', 60.0)):.0f}\u00a0%" if kon else "Non")),
              ("Niveau initial", f"{float(spot):.2f}".replace(".", ","))]

    dec_pts, dec_rate = float(spec.get("dec_pts", 0.0) or 0.0), float(spec.get("dec_rate", 0.0) or 0.0)
    if spec.get("mode") == "basket":
        modele = ("Le panier est simulé par des mouvements browniens géométriques corrélés "
                  "(décomposition de Cholesky), avec volatilités constantes.")
    else:
        modele = "Le sous-jacent suit un mouvement brownien géométrique à volatilité constante."
    if dec_pts > 0:
        modele += f" Décrément de {dec_pts:.2f} point(s) d'indice par an.".replace(".", ",")
    elif dec_rate > 0:
        modele += f" Décrément de {dec_rate * 100:.2f} % par an.".replace(".", ",")
    elif spec.get("div"):
        modele += f" Dividende continu de {float(spec['div']) * 100:.2f} %.".replace(".", ",")

    return {
        "titre": prod.name, "sous_jacent": spec.get("name") or "Sous-jacent", "ticker": spec.get("ticker", ""),
        "maturite": float(prod.maturity_years), "date_lancement": start, "spot": float(spot),
        "coupon_annuel": float(ss.get(f"{prefix}_cr_pct", 0.0)) / 100.0,
        "nature_coupon_court": NATURE_COURT.get(nat, ""),
        "barriere_rappel": float(prod.autocall.barrier), "barriere_capital": float(prod.capital.barrier),
        "protection": kon, "stats": stats, "n_sims": int(n), "times": times, "paths": res["paths"],
        "prob_recall": prob_recall, "barrier_path": res.get("barrier_path"),
        "shares": outcome_shares(res), "caracteristiques": carac, "dates": dates,
        "hypotheses": {"modele": modele, "r": float(r), "prime": PRIME_RISQUE, "mu": float(drift),
                       "vol": float(spec.get("vol", 0.0)),
                       "vol_source": "Volatilité calibrée sur l'historique de cours ou saisie par l'utilisateur.",
                       "source_data": "Yahoo Finance"},
    }


# ==================================================================
# Formulaire produit
# ==================================================================
def product_form(prefix: str, defaults: dict):
    """Formulaire produit. Retourne (product, spec, r, spot, name)."""
    st.markdown(f"#### {defaults['title']}")
    brochure_uploader(prefix)

    spec = underlying_form(prefix, default_vol=defaults["vol"])
    name = spec.get("name") or "Sous-jacent"

    st.divider()
    c3, c4 = st.columns(2)
    spot = field(c3, "Niveau initial", f"{prefix}_spot", 100.0, step=1.0, min_value=0.01)
    r = field(c4, "Taux sans risque (%)", f"{prefix}_r_pct", 2.5, step=0.1) / 100.0
    c5, c6 = st.columns(2)
    init_state(f"{prefix}_mat", float(defaults["maturity"]))
    maturity = c5.number_input("Maturité (ans)", step=0.25, format="%.2f", key=f"{prefix}_mat")
    init_state(f"{prefix}_freq", list(FREQ_LABEL.keys())[3])
    frequency = c6.selectbox("Constatation", list(FREQ_LABEL.keys()),
                             format_func=lambda k: FREQ_LABEL[k], key=f"{prefix}_freq")
    start = st.date_input("Date de lancement", value=date.today(), key=f"{prefix}_start")

    st.caption("Coupon")
    c7, c8 = st.columns(2)
    crate_annual = field(c7, "Coupon annuel (%)", f"{prefix}_cr_pct",
                         defaults["coupon"] * 100, step=0.25, min_value=0.0) / 100.0
    init_state(f"{prefix}_cnat", "conditional")
    cnat = c8.selectbox("Nature", NATURES, format_func=lambda x: NATURE_LABEL[x],
                        key=f"{prefix}_cnat")
    step = FREQ_STEP[frequency]
    crate_period = crate_annual * step

    if cnat == "accrued":
        n_per = max(int(round(float(maturity) / step)), 1)
        st.caption(f"Athena : rien n'est versé en cours de vie. À la sortie, le porteur "
                   f"reçoit 100% + {crate_period*100:.3f}% par constatation écoulée. "
                   f"Gain maximal au terme : {(1 + crate_period*n_per)*100:.1f}%. "
                   f"En cas de perte au terme, aucun coupon n'est versé.")
    else:
        st.caption(f"Soit {crate_period*100:.3f}% versé à chaque constatation "
                   f"({FREQ_LABEL[frequency].lower()}, {round(1/step)}/an).")

    c9, c10 = st.columns(2)
    cbar = field(c9, "Barr. coupon (%)", f"{prefix}_cbar_pct", 70.0, step=1.0,
                 disabled=(cnat != "conditional"), min_value=0.0) / 100.0
    init_state(f"{prefix}_cmem", True)
    cmem = c10.checkbox("Mémoire", disabled=(cnat != "conditional"), key=f"{prefix}_cmem")

    st.caption("Rappel & protection")
    c11, c12 = st.columns(2)
    abar = field(c11, "Barr. rappel (%)", f"{prefix}_abar_pct", 100.0, step=1.0,
                 min_value=0.0) / 100.0
    init_state(f"{prefix}_fc", 1.0)
    fcall = c12.number_input("1re constat. (an)", step=0.25, format="%.2f", key=f"{prefix}_fc")
    c13, c14 = st.columns(2)
    init_state(f"{prefix}_usd", bool(defaults["stepdown"]))
    usd = c13.checkbox("Step-down", key=f"{prefix}_usd")
    sd = field(c14, "Step-down (pts/an)", f"{prefix}_sd_pct", 5.0, step=0.5,
               disabled=not usd, min_value=0.0) / 100.0
    init_state(f"{prefix}_kon", True)
    kon = st.checkbox("Protection du capital", key=f"{prefix}_kon")
    kbar = field(st, "Barr. protection capital (%)", f"{prefix}_kbar_pct", 60.0, step=1.0,
                 disabled=not kon, min_value=0.0) / 100.0
    if not kon:
        kbar = 1.0
        st.caption("Sans protection : toute baisse du sous-jacent à l'échéance est supportée par le porteur.")

    product = StructuredProduct(
        name=f"Autocall {name}", maturity_years=float(maturity),
        underlying=Underlying(name, spec.get("ticker", ""), spot),
        frequency=frequency, start_date=start.isoformat(),
        coupon=Coupon(crate_period, cbar, cmem, cnat),
        autocall=Autocall(True, abar, fcall, sd if usd else 0.0),
        capital=CapitalProtection(kbar, True),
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
    n_sims = N_SIMS

    prod, spec, r, spot, name = product_form("S", dict(title="Produit", vol=0.20, maturity=8.0,
                                                       coupon=0.06, stepdown=True))
    drift = expected_return(r)
    brand = pdf_branding()

    if not spec.get("ready", True):
        st.warning("Calibre d'abord le sous-jacent.")
    elif st.button("Lancer l'analyse", type="primary", key="run_single"):
        with st.spinner("Simulation..."):
            cal, res, stats = run_product(prod, spec, r, spot, int(n_sims),
                                          seed=42, drift=drift)
        an = ProbabilityAnalyzer()
        n = int(n_sims)

        pdf_bytes, pdf_err = None, None
        try:
            pdf_bytes = generate_pdf(build_pdf_data(prod, spec, r, spot, drift, cal, res, stats, n),
                                     brand)
        except Exception as e:  # le PDF ne doit jamais empecher l'affichage de l'analyse
            pdf_err = e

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

            st.divider()
            if pdf_bytes is not None:
                _fname = "analyse_" + "".join(ch if ch.isalnum() else "_" for ch in str(name)).strip("_") + ".pdf"
                _kw = dict(label="Télécharger le rapport PDF", data=pdf_bytes, file_name=_fname,
                           mime="application/pdf", type="primary", key="dl_pdf")
                try:
                    # on_click="ignore" : le clic ne relance pas la page, les resultats restent affiches
                    st.download_button(on_click="ignore", **_kw)
                except TypeError:
                    st.download_button(**_kw)
            else:
                st.warning(f"Le rapport PDF n'a pas pu être généré : {pdf_err}")

        with s2:
            st.markdown("**Probabilité de rappel cumulée**")
            df = an.per_date_table(res, start_date=prod.start_date)
            cols = [c for c in ["Échéance", "Date", "Rappel cumulé"] if c in df.columns]
            df = df[cols]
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
    n_sims_c = N_SIMS

    colA, colB = st.columns(2)
    with colA:
        pA, specA, rA, spA, nA = product_form("A", dict(title="Produit A", vol=0.20,
                                                        maturity=8.0, coupon=0.06, stepdown=True))
        driftA = expected_return(rA)
    with colB:
        pB, specB, rB, spB, nB = product_form("B", dict(title="Produit B", vol=0.22,
                                                        maturity=6.0, coupon=0.05, stepdown=False))
        driftB = expected_return(rB)

    if not (specA.get("ready", True) and specB.get("ready", True)):
        st.warning("Calibre les deux sous-jacents.")
    elif st.button("Comparer", type="primary", key="run_cmp"):
        with st.spinner("Simulation..."):
            # Meme graine pour A et B : l'ecart mesure vient des parametres, pas du bruit.
            calA, resA, stA = run_product(pA, specA, rA, spA, int(n_sims_c), seed=42, drift=driftA)
            calB, resB, stB = run_product(pB, specB, rB, spB, int(n_sims_c), seed=42, drift=driftB)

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
        if p != "Personnalisé":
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
