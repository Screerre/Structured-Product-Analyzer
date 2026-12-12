"""
Upload d'une brochure PDF : lecture par Mistral (OCR) puis extraction des champs
du produit, qui remplissent le formulaire. Le CGP verifie avant de lancer l'analyse.

Principe : le formulaire doit refleter la brochure. Une information absente de la
brochure ne laisse pas une ancienne valeur par defaut : le champ est remis a un
etat neutre (ex. pas de step-down, pas de protection du capital).
"""
from __future__ import annotations

import json
import re

import pandas as pd
import streamlit as st

from compat import (FAMILIES, FAMILY_LABEL, UNDERLYINGS, UNDERLYING_LABEL, assess)
from core.calendar import FREQ_STEP
from market.data_provider import PRESET_TICKERS
from ui_underlying import _refresh_single

MODEL_OCR = "mistral-ocr-latest"
MODEL_CHAT = "mistral-large-latest"
MAX_CHARS = 60000

SYSTEM_PROMPT = """Tu es un assistant qui lit des brochures commerciales de produits structures (autocall) et en extrait les caracteristiques.
Reponds uniquement par un objet JSON avec exactement les cles ci-dessous. Si une information n'est pas dans le document, mets null. N'invente jamais de valeur.

Cles :
- sous_jacent : nom de l'indice ou de l'action (ex. "Euro Stoxx 50")
- maturite_ans : duree maximale du produit en annees (nombre)
- constatations_par_an : nombre de dates de constatation par an (1, 2, 4 ou 12 ; 252 si la constatation est quotidienne)
- coupon_annuel_pct : coupon exprime en % PAR AN du nominal (ex. 7.2). Si la brochure donne un coupon par periode (ex. 1,80% par trimestre), ramene-le a l'annuel (1,80 x 4 = 7.2).
- type_coupon : "conditionnel" (coupon verse a chaque date si l'indice est au-dessus de la barriere de coupon, type Phoenix), "capitalise" (gain cumule par periode ecoulee et verse uniquement a la sortie, au rappel ou a l'echeance, type Athena) ou "garanti"
- barriere_coupon_pct : barriere de versement du coupon en cours de vie, en % du niveau initial (ex. 70), null si le coupon n'est pas conditionnel en cours de vie
- effet_memoire : true si les coupons non verses sont rattrapes ensuite, false si le coupon est conditionnel sans memoire, null si le coupon n'est pas conditionnel
- barriere_rappel_pct : barriere de remboursement anticipe automatique, en % du niveau initial (ex. 100)
- premiere_constatation_rappel_ans : premiere date possible de rappel anticipe, en annees depuis la date de constatation initiale (ex. 1 ou 0.5)
- step_down : true si la barriere de rappel diminue au fil du temps pendant la vie du produit, sinon false
- step_down_pts : baisse de la barriere de rappel, en points de pourcentage, A CHAQUE PALIER (ex. 3 si la barriere perd 3 points a chaque palier), null s'il n'y a pas de step-down
- step_down_periodicite : "mensuelle", "trimestrielle", "semestrielle" ou "annuelle" : frequence a laquelle la barriere baisse de ce montant (ex. "annuelle" si elle perd 3 points chaque annee), null s'il n'y a pas de step-down ou si ce n'est pas precise
- protection_capital : true s'il existe une protection du capital a l'echeance (barriere, ou capital garanti), false si le capital est entierement expose a la baisse du sous-jacent sans aucune protection, null si le document ne le precise pas
- barriere_capital_pct : seuil en dessous duquel le capital est perdu a l'echeance, en % du niveau initial (ex. 60 si le capital est rembourse tant que l'indice ne baisse pas de plus de 40%). Mets 0 si le capital est integralement garanti. null s'il n'y a pas de protection ou si ce n'est pas precise.
- barriere_gain_echeance_pct : seuil de l'indice a l'echeance au-dessus duquel le gain final (coupons capitalises) est verse, en % du niveau initial (ex. 67). Si le gain n'est verse que lorsque l'indice est au niveau de la barriere de rappel, recopie cette barriere (ex. 100). null si non precise
- decrement_points_par_an : prelevement annuel en POINTS d'indice, uniquement si la brochure indique un decrement fixe en points (ex. "50 points"). Recopie le nombre tel qu'il est ecrit, sans le convertir. Si le decrement est exprime en pourcentage (ex. 5 % par an), ou s'il n'y a pas de decrement, mets null
- famille_produit : "autocall" (remboursement anticipe AUTOMATIQUE quand le sous-jacent est au-dessus d'une barriere a une date de constatation), "rappel_emetteur" (l'emetteur decide de rembourser ou non, produit callable, avec preavis), "rappel_coupons_cible" (remboursement anticipe quand la somme des coupons verses atteint un objectif, type target), "reverse_convertible" (coupon fixe, pas de rappel automatique, remboursement en titres ou en cash selon le niveau final), "capital_garanti" (capital garanti, pas de rappel automatique) ou "autre"
- type_sous_jacent : "indice_actions", "action", "panier_pondere" (plusieurs valeurs ponderees formant un seul indice), "worst_of" (la performance retenue est celle de la pire valeur du panier), "taux" (TEC, CMS, Euribor, swap...) ou "autre"
- barriere_continue : true si la barriere de perte en capital est surveillee pendant toute la vie du produit (chaque jour ou en continu), false si elle n'est regardee qu'a l'echeance, null si ce n'est pas precise
- decrement_pct_par_an : prelevement annuel exprime en POURCENTAGE du niveau de l'indice (ex. dividende forfaitaire de 3.16 % par an retranche de l'indice), null s'il n'y en a pas ou s'il est exprime en points
- coupons_garantis_nb : nombre de premieres periodes dont le coupon est verse sans aucune condition, null sinon
- rappel_coupons_cible_pct : pour un produit target, somme de coupons (en %) qui declenche le rappel, null sinon
- autres_mecanismes : liste de 5 phrases courtes maximum decrivant tout mecanisme particulier non couvert par les cles ci-dessus (levier, effet airbag, plafond du gain, effet cliquet, coupons mis en reserve...). Liste vide s'il n'y en a pas.
"""

SD_PERIOD_MAP = {"mensuelle": "Chaque mois", "trimestrielle": "Chaque trimestre",
                 "semestrielle": "Chaque semestre", "annuelle": "Chaque année"}
NATURE_MAP = {"conditionnel": "conditional", "capitalise": "accrued", "garanti": "guaranteed"}
PRESET_ALIASES = {"eurostoxx50": "Euro Stoxx 50", "cac40": "CAC 40", "dax": "DAX",
                  "sp500": "S&P 500", "nikkei225": "Nikkei 225"}


# ------------------------------------------------------------------
# Appel Mistral
# ------------------------------------------------------------------
def _load_mistral():
    """Accepte les deux generations du SDK (import different selon la version)."""
    try:
        from mistralai.client import Mistral
    except ImportError:
        from mistralai import Mistral
    return Mistral


def extract_brochure(pdf_bytes: bytes, filename: str) -> dict:
    """PDF -> texte (OCR) -> JSON des caracteristiques du produit."""
    try:
        api_key = st.secrets["MISTRAL_API_KEY"]
    except Exception:
        raise RuntimeError("clé MISTRAL_API_KEY absente des secrets Streamlit")

    Mistral = _load_mistral()
    client = Mistral(api_key=api_key)

    uploaded = client.files.upload(file={"file_name": filename, "content": pdf_bytes},
                                   purpose="ocr")
    try:
        signed = client.files.get_signed_url(file_id=uploaded.id)
        ocr = client.ocr.process(model=MODEL_OCR,
                                 document={"type": "document_url",
                                           "document_url": signed.url})
    finally:
        try:
            client.files.delete(file_id=uploaded.id)
        except Exception:
            pass

    text = "\n\n".join(p.markdown for p in ocr.pages)[:MAX_CHARS]
    if len(text.strip()) < 200:
        raise RuntimeError("le PDF semble vide ou illisible")

    resp = client.chat.complete(
        model=MODEL_CHAT,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": "Brochure :\n\n" + text}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    content = resp.choices[0].message.content
    if isinstance(content, list):
        content = "".join(
            (c.get("text", "") if isinstance(c, dict) else (getattr(c, "text", "") or ""))
            for c in content)
    content = (content or "").strip()
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.lower().startswith("json"):
            content = content[4:]
    return json.loads(content)


# ------------------------------------------------------------------
# Validation et application au formulaire
# ------------------------------------------------------------------
def _num(x, lo, hi):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


def _bool(x):
    return x if isinstance(x, bool) else None


def _enum(x, allowed):
    """Valeur d'une liste fermee, sinon None."""
    v = re.sub(r"[^a-z_]", "", str(x or "").strip().lower().replace(" ", "_").replace("-", "_"))
    return v if v in allowed else None


def _text_list(x, n=5, size=160):
    if not isinstance(x, list):
        return []
    out = [str(t).strip()[:size] for t in x if str(t or "").strip()]
    return out[:n]


def _match_preset(name):
    key = re.sub(r"[^a-z0-9]", "", str(name or "").lower())
    for alias, preset in PRESET_ALIASES.items():
        if alias in key and preset in PRESET_TICKERS:
            return preset
    return None


def clean(raw: dict) -> dict:
    """Ne garde que des valeurs plausibles ; le reste devient None."""
    nature = NATURE_MAP.get(str(raw.get("type_coupon") or "").strip().lower())
    conditional = (nature == "conditional")

    protection = _bool(raw.get("protection_capital"))
    barrier_cap = _num(raw.get("barriere_capital_pct"), 0, 200)
    if protection is None and barrier_cap is not None:
        protection = True
    if protection is False:
        barrier_cap = None

    step_down = _bool(raw.get("step_down"))
    sd_pts = _num(raw.get("step_down_pts"), 0, 100)
    if step_down is False:
        sd_pts = None

    return {
        "sous_jacent": raw.get("sous_jacent") or None,
        "maturite_ans": _num(raw.get("maturite_ans"), 0.25, 40),
        "constatations_par_an": _num(raw.get("constatations_par_an"), 1, 365),
        "coupon_annuel_pct": _num(raw.get("coupon_annuel_pct"), 0, 100),
        "type_coupon": nature,
        # Barriere de coupon et memoire n'ont de sens que pour un coupon conditionnel
        "barriere_coupon_pct": _num(raw.get("barriere_coupon_pct"), 0, 200) if conditional else None,
        "effet_memoire": _bool(raw.get("effet_memoire")) if conditional else None,
        "barriere_rappel_pct": _num(raw.get("barriere_rappel_pct"), 0, 200),
        "premiere_constatation_rappel_ans": _num(raw.get("premiere_constatation_rappel_ans"), 0.0, 40),
        "step_down": step_down,
        "step_down_pts": sd_pts,
        "step_down_periodicite": (_enum(raw.get("step_down_periodicite"), list(SD_PERIOD_MAP))
                                  if step_down is not False else None),
        "protection_capital": protection,
        "barriere_capital_pct": barrier_cap,
        "barriere_gain_echeance_pct": _num(raw.get("barriere_gain_echeance_pct"), 0, 200),
        "decrement_points_par_an": _num(raw.get("decrement_points_par_an"), 0, 100000),
        "decrement_pct_par_an": _num(raw.get("decrement_pct_par_an"), 0, 20),
        "famille_produit": _enum(raw.get("famille_produit"), FAMILIES),
        "type_sous_jacent": _enum(raw.get("type_sous_jacent"), UNDERLYINGS),
        "barriere_continue": _bool(raw.get("barriere_continue")),
        "coupons_garantis_nb": _num(raw.get("coupons_garantis_nb"), 0, 200),
        "rappel_coupons_cible_pct": _num(raw.get("rappel_coupons_cible_pct"), 0, 1000),
        "autres_mecanismes": _text_list(raw.get("autres_mecanismes")),
    }


def apply_to_state(prefix: str, d: dict):
    """
    Ecrit les valeurs lues dans les cles des widgets (avant leur creation).
    Une information absente remet le champ a un etat neutre, pour que le
    formulaire reste coherent avec la brochure.
    """
    ss = st.session_state

    # Sous-jacent : preselection si reconnu, sinon a saisir a la main
    ss[f"{prefix}_mode"] = "Indice unique"
    preset = _match_preset(d["sous_jacent"])
    if preset:
        ss[f"{prefix}_preset"] = preset
        ss[f"{prefix}_ticker"] = PRESET_TICKERS[preset]
        _refresh_single(prefix)
    else:
        ss[f"{prefix}_preset"] = "Personnalisé"
        ss[f"{prefix}_ticker"] = ""
    # Le decrement est remis a zero quand la brochure n'en indique pas (sinon la valeur
    # d'une brochure precedente restait en place et faussait toute la simulation).
    # Un decrement en points prime ; sinon un decrement en % (fraction : 3,16 % -> 0,0316).
    pts = float(d["decrement_points_par_an"] or 0.0)
    ss[f"{prefix}_decpts"] = pts
    ss[f"{prefix}_decrate"] = 0.0 if pts > 0 else float(d.get("decrement_pct_par_an") or 0.0) / 100.0

    # Famille et type de sous-jacent lus (modifiables par le CGP dans le bloc de correction)
    ss[f"{prefix}_fam"] = d.get("famille_produit") or "autocall"
    ss[f"{prefix}_utype"] = d.get("type_sous_jacent") or "indice_actions"

    if d["maturite_ans"] is not None:
        ss[f"{prefix}_mat"] = float(d["maturite_ans"])
    if d["constatations_par_an"]:
        target = 1.0 / d["constatations_par_an"]
        ss[f"{prefix}_freq"] = min(FREQ_STEP, key=lambda k: abs(FREQ_STEP[k] - target))
    if d["coupon_annuel_pct"] is not None:
        ss[f"{prefix}_cr_pct"] = float(d["coupon_annuel_pct"])
    if d["type_coupon"]:
        ss[f"{prefix}_cnat"] = d["type_coupon"]

    # Coupon conditionnel : barriere et memoire ; sinon remis a neutre (champs grises)
    if d["barriere_coupon_pct"] is not None:
        ss[f"{prefix}_cbar_pct"] = float(d["barriere_coupon_pct"])
    ss[f"{prefix}_cmem"] = bool(d["effet_memoire"]) if d["effet_memoire"] is not None else False

    if d["barriere_rappel_pct"] is not None:
        ss[f"{prefix}_abar_pct"] = float(d["barriere_rappel_pct"])
    if d["premiere_constatation_rappel_ans"] is not None:
        ss[f"{prefix}_fc"] = float(d["premiere_constatation_rappel_ans"])

    # Step-down : absent de la brochure = pas de step-down
    usd = bool(d["step_down"]) if d["step_down"] is not None else False
    ss[f"{prefix}_usd"] = usd
    if usd and d["step_down_pts"] is not None:
        ss[f"{prefix}_sd_pct"] = float(d["step_down_pts"])
    # Periodicite lue ; sinon "Chaque année" par defaut, modifiable dans le menu deroulant
    ss[f"{prefix}_sdper"] = SD_PERIOD_MAP.get(d.get("step_down_periodicite"), "Chaque année")

    # Protection du capital : seulement si la brochure le precise
    if d["protection_capital"] is not None:
        ss[f"{prefix}_kon"] = d["protection_capital"]
    if d["barriere_capital_pct"] is not None:
        ss[f"{prefix}_kbar_pct"] = float(d["barriere_capital_pct"])

    # Barriere de gain a l'echeance (Athena) : cochee seulement si elle differe de la barriere de capital
    gb = d.get("barriere_gain_echeance_pct")
    cb = d.get("barriere_capital_pct")
    ss[f"{prefix}_gon"] = bool(gb is not None and d["type_coupon"] == "accrued"
                               and (cb is None or gb > cb + 1e-9))
    if gb is not None:
        ss[f"{prefix}_gbar_pct"] = float(gb)


def _summary_rows(d: dict):
    labels = [
        ("sous_jacent", "Sous-jacent", "{}"),
        ("maturite_ans", "Maturité", "{:g} ans"),
        ("constatations_par_an", "Constatations par an", "{:g}"),
        ("coupon_annuel_pct", "Coupon annuel", "{:g} %"),
        ("type_coupon", "Nature du coupon", "{}"),
        ("barriere_coupon_pct", "Barrière de coupon", "{:g} %"),
        ("effet_memoire", "Effet mémoire", "{}"),
        ("barriere_rappel_pct", "Barrière de rappel", "{:g} %"),
        ("premiere_constatation_rappel_ans", "1re constatation de rappel", "{:g} an"),
        ("step_down", "Step-down", "{}"),
        ("step_down_pts", "Step-down", "{:g} points par palier"),
        ("step_down_periodicite", "Périodicité du step-down", "{}"),
        ("protection_capital", "Protection du capital", "{}"),
        ("barriere_capital_pct", "Barrière de capital", "{:g} %"),
        ("barriere_gain_echeance_pct", "Barrière du gain à l'échéance", "{:g} %"),
        ("decrement_points_par_an", "Décrément", "{:g} points/an"),
        ("decrement_pct_par_an", "Décrément", "{:g} %/an"),
        ("famille_produit", "Famille de produit", "{}"),
        ("type_sous_jacent", "Type de sous-jacent", "{}"),
        ("barriere_continue", "Barrière de capital surveillée en continu", "{}"),
        ("coupons_garantis_nb", "Premiers coupons garantis", "{:g}"),
        ("rappel_coupons_cible_pct", "Cible de coupons cumulés", "{:g} %"),
        ("autres_mecanismes", "Autres mécanismes relevés", "{}"),
    ]
    rows = []
    for key, label, fmt in labels:
        v = d.get(key)
        if key == "famille_produit" and v:
            v = FAMILY_LABEL.get(v, v)
        elif key == "type_sous_jacent" and v:
            v = UNDERLYING_LABEL.get(v, v)
        if key == "autres_mecanismes":
            rows.append((label, " ; ".join(v) if v else "aucun"))
        elif v is None:
            rows.append((label, "non trouvé"))
        elif isinstance(v, bool):
            rows.append((label, "oui" if v else "non"))
        else:
            rows.append((label, fmt.format(v)))
    return rows


# ------------------------------------------------------------------
# Composant
# ------------------------------------------------------------------
def _max_obs_per_year() -> float:
    """Nombre maximal de constatations par an que le calendrier du moteur sait representer."""
    try:
        return float(max(round(1.0 / v) for v in FREQ_STEP.values() if v > 0))
    except Exception:
        return 12.0


def _render_assessment(a: dict, data: dict):
    if a["level"] == "bloque":
        st.error(f"Produit non modélisé : {a['title']}")
        for m in a["blocking"]:
            st.markdown(f"- {m}")
        st.caption("Aucun calcul n'est lancé : l'outil préfère ne rien afficher plutôt qu'un chiffre faux. "
                   "Si la lecture automatique s'est trompée, corrige-la dans le bloc ci-dessous.")
    elif a["level"] == "approx":
        st.warning(f"Produit reconnu : {a['title']}. Résultat approximatif sur certains points :")
        for m in a["approx"]:
            st.markdown(f"- {m}")
    else:
        st.success(f"Produit reconnu : {a['title']}. Vérifie les champs avant de lancer l'analyse.")
    for n in a["notes"]:
        st.caption(n)
    if data.get("famille_produit") is None:
        st.caption("Famille de produit non précisée dans la brochure : autocall retenu par défaut.")


def brochure_uploader(prefix: str):
    """
    A appeler tout en haut du formulaire, AVANT les autres champs : les valeurs sont
    ecrites dans session_state avant la creation des widgets concernes.
    Depose aussi dans session_state[f"{prefix}_assess"] le verdict de compatibilite.
    """
    f = st.file_uploader("Brochure PDF (remplit les champs automatiquement)",
                         type=["pdf"], key=f"{prefix}_pdf")
    sig_key = f"{prefix}_pdf_sig"
    if f is None:
        st.session_state.pop(sig_key, None)
        st.session_state.pop(f"{prefix}_pdf_data", None)
        st.session_state.pop(f"{prefix}_pdf_err", None)
        st.session_state.pop(f"{prefix}_assess", None)
        return

    sig = f"{f.name}-{f.size}"
    if st.session_state.get(sig_key) != sig:
        st.session_state[sig_key] = sig
        st.session_state.pop(f"{prefix}_pdf_err", None)
        st.session_state.pop(f"{prefix}_assess", None)
        with st.spinner("Lecture de la brochure..."):
            try:
                data = clean(extract_brochure(f.getvalue(), f.name))
                apply_to_state(prefix, data)
                st.session_state[f"{prefix}_pdf_data"] = data
            except Exception as exc:
                st.session_state.pop(f"{prefix}_pdf_data", None)
                st.session_state[f"{prefix}_pdf_err"] = f"{type(exc).__name__} : {str(exc)[:300]}"

    err = st.session_state.get(f"{prefix}_pdf_err")
    data = st.session_state.get(f"{prefix}_pdf_data")
    if err:
        st.error(f"Lecture impossible ({err}). Tu peux remplir les champs à la main.")
    elif data:
        ss = st.session_state
        ss.setdefault(f"{prefix}_fam", data.get("famille_produit") or "autocall")
        ss.setdefault(f"{prefix}_utype", data.get("type_sous_jacent") or "indice_actions")

        banner = st.container()          # reserve en haut, rempli apres les corrections
        with st.expander("Corriger la lecture du produit"):
            st.selectbox("Famille de produit", FAMILIES, format_func=lambda k: FAMILY_LABEL[k],
                         key=f"{prefix}_fam")
            st.selectbox("Type de sous-jacent", UNDERLYINGS, format_func=lambda k: UNDERLYING_LABEL[k],
                         key=f"{prefix}_utype")
            st.caption("À modifier si la lecture automatique s'est trompée : le verdict ci-dessus "
                       "est recalculé avec ton choix.")

        checked = dict(data)
        checked["famille_produit"] = ss[f"{prefix}_fam"]
        checked["type_sous_jacent"] = ss[f"{prefix}_utype"]
        a = assess(checked, max_obs=_max_obs_per_year())
        ss[f"{prefix}_assess"] = a

        with banner:
            _render_assessment(a, data)
            if a["level"] != "bloque" and data.get("sous_jacent") and not _match_preset(data["sous_jacent"]):
                st.warning(f"Sous-jacent « {data['sous_jacent']} » non reconnu : choisis-le ou saisis "
                           f"son ticker et sa volatilité dans le formulaire ci-dessous.")
        with st.expander("Valeurs lues dans la brochure"):
            st.dataframe(pd.DataFrame(_summary_rows(data), columns=["Champ", "Valeur lue"]),
                         hide_index=True, use_container_width=True)
