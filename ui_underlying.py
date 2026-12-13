"""
Composant Streamlit : construction du sous-jacent.

Deux modes :
  * Indice unique    -> un ticker, comportement historique de l'outil
  * Panier construit -> N tickers ponderes, indice reconstitue

underlying_form() retourne un `spec` dict que build_simulator() transforme en
simulateur, indifferemment MarketSimulator ou BasketSimulator (meme interface,
ProductEngine ne voit aucune difference).

Trois modes : indice unique, panier construit (performance ponderee, worst-of ou best-of) et
taux de reference (CMS, TEC...). Des niveaux moyennes (fixing initial, niveau observe) sont
disponibles pour les modes actions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from market.data_provider import PRESET_TICKERS, fetch_market_data
from market.basket_data import fetch_basket, reconstruct_index, basket_vol
from simulation.montecarlo import MarketSimulator
from simulation.basket import BasketSimulator
from simulation.multi import MultiAssetSimulator
from simulation.rates import RateSimulator

PRESET_KEYS = list(PRESET_TICKERS.keys())
LOOKBACKS = {"90 jours": 90, "250 jours (1 an)": 365, "500 jours (2 ans)": 730,
             "1250 jours (5 ans)": 1825}
REBAL = {"Trimestriel": 0.25, "Mensuel": 1 / 12, "Annuel": 1.0, "Aucun (buy and hold)": None}
REBAL_PANDAS = {0.25: "Q", 1 / 12: "M", 1.0: "A", None: None}


MODES = ["Indice unique", "Panier construit", "Taux"]
AGGS = ["Pondérée", "Worst-of", "Best-of"]
AGG_CODE = {"Pondérée": "weighted", "Worst-of": "worst", "Best-of": "best"}


def mode_for(utype: str, fam: str | None = None) -> str:
    """Mode du formulaire correspondant au type de sous-jacent lu (ou choisi)."""
    if utype == "taux" or fam == "rappel_emetteur":
        return "Taux"
    if utype in ("worst_of", "best_of", "panier_pondere"):
        return "Panier construit"
    return "Indice unique"


def _init(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return key


# ==================================================================
# Callbacks
# ==================================================================
def _on_preset(prefix: str):
    p = st.session_state[f"{prefix}_preset"]
    if PRESET_TICKERS.get(p):          # la presélection « personnalisée » a un ticker vide
        st.session_state[f"{prefix}_ticker"] = PRESET_TICKERS[p]
    _refresh_single(prefix)


def _refresh_single(prefix: str):
    """Recalibre vol et dividende. Ecrit DIRECTEMENT dans les cles des widgets."""
    tkr = str(st.session_state.get(f"{prefix}_ticker", "")).strip()
    win = st.session_state.get(f"{prefix}_win", "500 jours (2 ans)")
    if not tkr:
        st.session_state[f"{prefix}_info"] = "Renseigne un ticker."
        st.session_state[f"{prefix}_ok"] = False
        return
    try:
        v, d, info = fetch_market_data(tkr, LOOKBACKS[win])
    except Exception as exc:
        st.session_state[f"{prefix}_info"] = f"Échec : {exc}"
        st.session_state[f"{prefix}_ok"] = False
        return
    if v is not None:
        st.session_state[f"{prefix}_voln"] = round(float(v), 5)
        if d is not None:
            st.session_state[f"{prefix}_divn"] = round(float(d), 5)
    st.session_state[f"{prefix}_info"] = info
    st.session_state[f"{prefix}_ok"] = v is not None


def _refresh_basket(prefix: str):
    """Telecharge le panier et stocke le resultat calibre en session."""
    df = st.session_state.get(f"{prefix}_basket_df")
    if df is None or len(df) == 0:
        return
    poids = pd.to_numeric(df["Poids (%)"], errors="coerce").fillna(0)
    rows = [(str(t).strip().upper(), float(p))
            for t, p in zip(df["Ticker"], poids)
            if str(t).strip() and float(p) > 0]
    if len(rows) < 2:
        st.session_state[f"{prefix}_basket_res"] = {
            "ok": False, "info": "Il faut au moins deux lignes avec un poids positif."}
        return
    win = st.session_state.get(f"{prefix}_bwin", "500 jours (2 ans)")
    try:
        res = fetch_basket(tuple(t for t, _ in rows), LOOKBACKS[win])
    except Exception as exc:
        res = {"ok": False, "info": f"Échec : {exc}"}
    if res.get("ok"):
        wmap = dict(rows)
        w = np.array([wmap[t] for t in res["tickers"]], dtype=float)
        res["weights"] = w / w.sum()
    st.session_state[f"{prefix}_basket_res"] = res


# ==================================================================
# Niveaux moyennes et taux
# ==================================================================
def _averaging_form(prefix: str) -> dict:
    """Niveau initial moyenne, niveau observe moyenne. Retourne des cles de spec (vide si inutile)."""
    ss = st.session_state
    active = bool(ss.get(f"{prefix}_avg_init_on") or ss.get(f"{prefix}_avg_obs_on"))
    out = {}
    with st.expander("Niveaux moyennés (fixing initial, niveau observé)", expanded=active):
        _init(f"{prefix}_avg_init_on", False)
        if st.checkbox("Niveau initial = moyenne de plusieurs relevés", key=f"{prefix}_avg_init_on"):
            a, b = st.columns(2)
            _init(f"{prefix}_avg_init_n", 5)
            _init(f"{prefix}_avg_init_dur", round(5 / 252, 4))
            n = int(a.number_input("Nombre de relevés", min_value=2, step=1, key=f"{prefix}_avg_init_n"))
            dur = float(b.number_input("Étalés sur (années)", min_value=0.001, step=0.01, format="%.4f",
                                       key=f"{prefix}_avg_init_dur"))
            out["avg_init"] = (n, dur)
            st.caption("Exemple : 5 jours ouvrés ≈ 0,0198 an ; 28 relevés hebdomadaires ≈ 0,54 an.")
        else:
            keep_state(f"{prefix}_avg_init_n", 5)
            keep_state(f"{prefix}_avg_init_dur", round(5 / 252, 4))
        _init(f"{prefix}_avg_obs_on", False)
        if st.checkbox("Niveau observé = moyenne sur une fenêtre avant chaque date", key=f"{prefix}_avg_obs_on"):
            a, b = st.columns(2)
            _init(f"{prefix}_avg_obs_n", 6)
            _init(f"{prefix}_avg_obs_win", 0.5)
            _init(f"{prefix}_avg_obs_final", False)
            n = int(a.number_input("Nombre de relevés", min_value=2, step=1, key=f"{prefix}_avg_obs_n"))
            win = float(b.number_input("Fenêtre (années)", min_value=0.001, step=0.05, format="%.3f",
                                       key=f"{prefix}_avg_obs_win"))
            final_only = st.checkbox("Moyenne appliquée à la dernière date seulement (fixing final)",
                                     key=f"{prefix}_avg_obs_final")
            out["avg_obs"] = (n, win, final_only)
        else:
            keep_state(f"{prefix}_avg_obs_n", 6)
            keep_state(f"{prefix}_avg_obs_win", 0.5)
            keep_state(f"{prefix}_avg_obs_final", False)
    return out


def keep_state(key, default):
    """Conserve la valeur d'un champ masque (Streamlit efface l'etat d'un widget non affiche)."""
    v = st.session_state.get(key, default)
    st.session_state[key] = v
    return v


def _rate_form(prefix: str) -> dict:
    """
    Parametres du MODELE de taux. Le niveau actuel du taux est saisi dans le formulaire produit :
    il n'est jamais deduit ni pre-rempli avec une valeur de marche.
    """
    _init(f"{prefix}_rate_name", "Taux de référence")
    st.text_input("Nom du taux", key=f"{prefix}_rate_name", help="Ex. CMS 10 ans, TEC 10 ans.")
    a, b = st.columns(2)
    _init(f"{prefix}_rate_vol", 0.90)
    _init(f"{prefix}_rate_mr", 0.15)
    vol = a.number_input("Volatilité du taux (points de % par an)", min_value=0.01, step=0.05, format="%.2f",
                         key=f"{prefix}_rate_vol",
                         help="Volatilité ABSOLUE : 0,90 signifie que le taux bouge d'environ 0,90 point de % par an.")
    mr = b.number_input("Retour à la moyenne (par an)", min_value=0.01, step=0.05, format="%.2f",
                        key=f"{prefix}_rate_mr")
    _init(f"{prefix}_rate_mean_on", False)
    mean = None
    if st.checkbox("Moyenne de long terme différente du niveau actuel", key=f"{prefix}_rate_mean_on"):
        _init(f"{prefix}_rate_mean", 3.0)
        mean = float(st.number_input("Moyenne de long terme du taux (%)", step=0.1, format="%.2f",
                                     key=f"{prefix}_rate_mean"))
    else:
        keep_state(f"{prefix}_rate_mean", 3.0)
    st.caption("Modèle de taux gaussien à retour à la moyenne. La volatilité et le retour à la moyenne sont des "
               "paramètres de modèle à calibrer, pas des données de marché. L'actualisation se fait à taux plat.")
    return {"mode": "rate", "ready": True, "name": st.session_state.get(f"{prefix}_rate_name") or "Taux",
            "ticker": "", "rate_vol": float(vol), "rate_mr": float(mr), "rate_mean": mean,
            "dec_pts": 0.0, "dec_rate": 0.0, "vol": float(vol), "div": 0.0}


# ==================================================================
# Formulaire
# ==================================================================
def underlying_form(prefix: str, default_vol: float = 0.20) -> dict:
    """Affiche le constructeur de sous-jacent et retourne un `spec`."""
    _init(f"{prefix}_mode", "Indice unique")
    mode = st.radio("Type de sous-jacent", MODES, horizontal=True, key=f"{prefix}_mode")

    # ---------------- Mode taux : pas de decrement, pas de moyenne ----------------
    if mode == "Taux":
        return _rate_form(prefix)

    d1, d2 = st.columns(2)
    _init(f"{prefix}_decpts", 0.0)
    _init(f"{prefix}_decrate", 0.0)
    dec_pts = d1.number_input(
        "Décrément (points/an)", step=1.0, format="%.2f", key=f"{prefix}_decpts",
        help="Convention marché française. 50 points coûtent 5% à un indice base 1000, "
             "mais 7,1% si l'indice tombe à 700 : le prélèvement se durcit quand le "
             "marché baisse, donc quand la barrière de capital est menacée.")
    dec_rate = d2.number_input("Décrément (%/an)", step=0.001, format="%.5f",
                               key=f"{prefix}_decrate", disabled=(dec_pts > 0))

    avg = _averaging_form(prefix)

    # ---------------- Mode 1 : ticker unique ----------------
    if mode == "Indice unique":
        _init(f"{prefix}_preset", PRESET_KEYS[0])
        _init(f"{prefix}_ticker", PRESET_TICKERS.get(st.session_state[f"{prefix}_preset"], ""))
        _init(f"{prefix}_win", "500 jours (2 ans)")
        _init(f"{prefix}_voln", float(default_vol))
        _init(f"{prefix}_divn", 0.03)

        preset = st.selectbox("Présélection", PRESET_KEYS, key=f"{prefix}_preset",
                              on_change=_on_preset, args=(prefix,))
        ticker = st.text_input("Ticker", key=f"{prefix}_ticker",
                               on_change=_refresh_single, args=(prefix,))
        st.selectbox("Fenêtre de calibration", list(LOOKBACKS.keys()), key=f"{prefix}_win",
                     on_change=_refresh_single, args=(prefix,))
        st.button("Forcer la récupération", key=f"{prefix}_fetch",
                  on_click=_refresh_single, args=(prefix,))

        info = st.session_state.get(f"{prefix}_info")
        if info:
            (st.success if st.session_state.get(f"{prefix}_ok") else st.warning)(info)

        c1, c2 = st.columns(2)
        vol = c1.number_input("Volatilité", step=0.00001, format="%.5f", key=f"{prefix}_voln")
        div = c2.number_input("Dividende", step=0.00001, format="%.5f", key=f"{prefix}_divn",
                              disabled=(dec_pts > 0 or dec_rate > 0))

        name = preset if PRESET_TICKERS.get(preset) else (ticker or "Sous-jacent")
        return {"mode": "single", "ready": bool(str(ticker).strip()), "name": name,
                "ticker": ticker, "vol": float(vol),
                "div": 0.0 if (dec_pts or dec_rate) else float(div),
                "dec_pts": float(dec_pts), "dec_rate": float(dec_rate), **avg}

    # ---------------- Mode 2 : panier ----------------
    _init(f"{prefix}_basket_df", pd.DataFrame({
        "Ticker": ["ASML.AS", "MC.PA", "NVDA", "JPM"],
        "Poids (%)": [25.0, 25.0, 25.0, 25.0],
    }))
    _init(f"{prefix}_bwin", "500 jours (2 ans)")
    _init(f"{prefix}_rebal", "Trimestriel")
    _init(f"{prefix}_agg", "Pondérée")
    agg_label = st.radio("Performance retenue", AGGS, horizontal=True, key=f"{prefix}_agg",
                         help="Pondérée : indice reconstitué du panier. Worst-of : la performance de la PIRE "
                              "valeur à chaque date. Best-of : celle de la meilleure.")
    agg = AGG_CODE[agg_label]

    edited = st.data_editor(
        st.session_state[f"{prefix}_basket_df"], num_rows="dynamic",
        use_container_width=True, key=f"{prefix}_editor",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", help="Symbole Yahoo Finance"),
            "Poids (%)": st.column_config.NumberColumn("Poids (%)", min_value=0.0,
                                                       max_value=100.0, step=0.5, format="%.2f"),
        },
    )
    st.session_state[f"{prefix}_basket_df"] = edited

    total = float(pd.to_numeric(edited["Poids (%)"], errors="coerce").fillna(0).sum())
    cA, cB, cC = st.columns([2, 2, 1])
    cA.selectbox("Fenêtre de calibration", list(LOOKBACKS.keys()), key=f"{prefix}_bwin")
    cB.selectbox("Rebalancement", list(REBAL.keys()), key=f"{prefix}_rebal",
                 help="Un panier rebalancé n'a pas la même dynamique qu'un buy and hold. "
                      "Les indices de marché sont quasi tous rebalancés trimestriellement.")
    cC.metric("Somme", f"{total:.1f}%")
    if abs(total - 100.0) > 0.01:
        st.caption(f"Somme à {total:.2f}%, les poids seront renormalisés à 100%.")

    st.button("Calibrer le panier", key=f"{prefix}_bfetch", type="secondary",
              on_click=_refresh_basket, args=(prefix,))

    res = st.session_state.get(f"{prefix}_basket_res")
    base_ko = {"mode": "basket", "ready": False, "name": "Panier", "agg": agg,
               "dec_pts": float(dec_pts), "dec_rate": float(dec_rate)}
    if not res:
        st.info("Renseigne les lignes puis clique sur Calibrer le panier.")
        return base_ko
    if not res.get("ok"):
        st.warning(res.get("info", "Calibration impossible."))
        return base_ko

    st.success(res["info"])
    w = res["weights"]
    bvol = basket_vol(res["vols"], res["corr"], w)
    avg_vol = float(np.dot(w, res["vols"]))

    m = st.columns(3)
    m[0].metric("Vol du panier", f"{bvol*100:.1f}%")
    m[1].metric("Vol moyenne pondérée", f"{avg_vol*100:.1f}%")
    m[2].metric("Gain de diversification", f"{(1 - bvol/avg_vol)*100:.1f}%")
    st.caption("L'écart entre les deux vols mesure la diversification réelle. S'il est "
               "faible, les secteurs affichés ne sont qu'un seul facteur de risque. "
               "Corrélation historique de temps calme : elle monte vers 1 dans les krachs, "
               "donc ce gain est surestimé dans les scénarios de perte.")

    with st.expander("Matrice de corrélation"):
        st.dataframe(
            pd.DataFrame(res["corr"], index=res["tickers"], columns=res["tickers"])
            .style.format("{:+.2f}").background_gradient(cmap="RdYlGn_r", vmin=-1, vmax=1),
            use_container_width=True)

    with st.expander("Backtest de l'indice reconstitué"):
        rebal_y = REBAL[st.session_state[f"{prefix}_rebal"]]
        brut = reconstruct_index(res["closes"], w, rebalance=REBAL_PANDAS[rebal_y])
        serie = reconstruct_index(res["closes"], w, rebalance=REBAL_PANDAS[rebal_y],
                                  decrement_points=dec_pts, decrement_rate=dec_rate)
        st.line_chart(pd.DataFrame({"Sans décrément": brut, "Avec décrément": serie}))
        if dec_pts or dec_rate:
            drag = (brut.iloc[-1] - serie.iloc[-1]) / brut.iloc[-1]
            st.caption(f"Coût cumulé du décrément : {drag*100:.1f}% du niveau final.")
        st.caption("Reconstitution ex post à partir des composants actuels. Ce n'est PAS "
                   "la performance d'un indice réellement publié : les constituants "
                   "d'aujourd'hui ont été sélectionnés en connaissant le passé.")

    if agg != "weighted":
        st.caption(f"{agg_label} : la performance retenue à chaque date est celle de la "
                   f"{'pire' if agg == 'worst' else 'meilleure'} valeur ; les poids et le rebalancement "
                   f"ne servent pas. La corrélation historique est celle des temps calmes : elle monte "
                   f"dans les krachs, ce qui joue contre le worst-of.")
    if agg == "weighted" and avg:
        st.caption("Avec des niveaux moyennés, le panier pondéré est simulé comme une moyenne pondérée des "
                   "performances, sans le rebalancement trimestriel : approximation.")
    ok_dec = not (dec_pts > 0 and (agg != "weighted" or bool(avg)))
    return {"mode": "basket", "ready": ok_dec, "name": ("Panier " + agg_label.lower()) if agg != "weighted" else "Panier reconstruit",
            "agg": agg, **avg,
            **({} if ok_dec else {"block_msg": "Un décrément en points ne s'applique pas à un panier worst-of, best-of ou à niveaux moyennés : "
                                              "il se définit sur le niveau d'un seul indice."}),
            "ticker": ", ".join(res["tickers"]),
            "weights": w, "vols": res["vols"], "corr": res["corr"], "divs": res["divs"],
            "tickers": res["tickers"],
            "rebalance_years": REBAL[st.session_state[f"{prefix}_rebal"]],
            "vol": bvol, "div": 0.0,
            "dec_pts": float(dec_pts), "dec_rate": float(dec_rate)}


# ==================================================================
# Fabrique de simulateur
# ==================================================================
def build_simulator(spec: dict, spot: float, r: float, seed=None, drift: float | None = None):
    """
    Transforme un `spec` en simulateur. ProductEngine ne voit aucune difference.

    drift=None  -> mesure risque-neutre (valorisation)
    drift=0.07  -> mesure reelle (probabilites montrees au client)

    Dans les deux cas `r` reste le taux d'ACTUALISATION : le drift ne le remplace pas.
    """
    if not spec.get("ready", True):
        raise ValueError("Sous-jacent non calibré.")

    if spec.get("mode") == "rate":
        return RateSimulator(spot=spot, r=r, sigma=spec["rate_vol"], mean_reversion=spec["rate_mr"],
                             long_term=spec.get("rate_mean"), seed=seed)

    avg_i, avg_o = spec.get("avg_init"), spec.get("avg_obs")
    agg = spec.get("agg", "weighted")
    if spec.get("mode") == "basket" and (agg in ("worst", "best") or avg_i or avg_o):
        # Worst-of, best-of ou niveaux moyennes : simulateur multi-actifs (niveau agrege = spot x performance)
        return MultiAssetSimulator(
            spot=spot, r=r, drift=drift, sigmas=spec["vols"], corr=spec["corr"],
            aggregation={"worst": "worst", "best": "best"}.get(agg, "average"), weights=spec["weights"],
            decrement_rate=spec["dec_rate"], decrement_points=spec["dec_pts"],
            **_avg_kwargs(avg_i, avg_o), steps_per_year=12, seed=seed)

    if spec.get("mode") != "basket" and (avg_i or avg_o):
        # Indice unique avec niveau initial ou observe moyenne
        dec = bool(spec.get("dec_pts") or spec.get("dec_rate"))
        return MultiAssetSimulator(
            spot=spot, r=r, drift=drift, sigmas=[spec["vol"]], corr=[[1.0]],
            div_yields=None if dec else [spec["div"]], aggregation="worst",
            decrement_rate=spec.get("dec_rate", 0.0), decrement_points=spec.get("dec_pts", 0.0),
            **_avg_kwargs(avg_i, avg_o), steps_per_year=52 if dec else 12, seed=seed)

    if spec.get("mode") == "basket":
        return BasketSimulator(
            spot=spot, r=r, drift=drift,
            weights=spec["weights"], sigmas=spec["vols"], corr=spec["corr"],
            div_yields=spec["divs"], total_return=True,
            rebalance_years=spec["rebalance_years"],
            decrement_points=spec["dec_pts"], decrement_rate=spec["dec_rate"],
            steps_per_year=52, seed=seed)

    # Mono-actif avec decrement (en points OU en %) : BasketSimulator a un constituant,
    # car le decrement est retranche au niveau sur une grille fine. Sans cela, un decrement
    # en % etait ignore (le dividende etait mis a 0 puis plus rien n'etait retranche).
    if spec.get("dec_pts") or spec.get("dec_rate"):
        return BasketSimulator(
            spot=spot, r=r, drift=drift,
            weights=[1.0], sigmas=[spec["vol"]], corr=[[1.0]],
            total_return=True, rebalance_years=None,
            decrement_points=spec.get("dec_pts", 0.0), decrement_rate=spec.get("dec_rate", 0.0),
            steps_per_year=52, seed=seed)

    return MarketSimulator(spot=spot, r=r, sigma=spec["vol"], div_yield=spec["div"],
                           seed=seed, drift=drift)


def _avg_kwargs(avg_i, avg_o) -> dict:
    """Arguments de MultiAssetSimulator pour les niveaux moyennes."""
    kw = {}
    if avg_i:
        n, dur = avg_i
        kw["initial_avg_times"] = np.linspace(dur / n, dur, int(n))
    if avg_o:
        n, win, final_only = avg_o
        kw.update(avg_points=int(n), avg_window_years=float(win), avg_final_only=bool(final_only))
    return kw
