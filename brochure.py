"""
Upload d'une brochure PDF : lecture par Mistral (OCR) puis extraction des champs
du produit, qui remplissent le formulaire. Le CGP verifie avant de lancer l'analyse.
"""
from __future__ import annotations

import json
import re

import pandas as pd
import streamlit as st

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
- constatations_par_an : nombre de dates de constatation par an (1, 2, 4 ou 12)
- coupon_annuel_pct : coupon exprime en % PAR AN du nominal (ex. 7.2). Si la brochure donne un coupon par periode (ex. 1,80% par trimestre), ramene-le a l'annuel (1,80 x 4 = 7.2).
- type_coupon : "conditionnel" (coupon verse a chaque date si l'indice est au-dessus de la barriere de coupon, type Phoenix), "capitalise" (gain cumule par periode ecoulee et verse uniquement a la sortie, au rappel ou a l'echeance, type Athena) ou "garanti"
- barriere_coupon_pct : barriere de versement du coupon en cours de vie, en % du niveau initial (ex. 70), null si le coupon n'est pas conditionnel en cours de vie
- effet_memoire : true si les coupons non verses sont rattrapes ensuite, sinon false
- barriere_rappel_pct : barriere de remboursement anticipe automatique, en % du niveau initial (ex. 100)
- premiere_constatation_rappel_ans : premiere date possible de rappel anticipe, en annees depuis la date de constatation initiale (ex. 1 ou 0.5)
- step_down : true si la barriere de rappel diminue au fil du temps pendant la vie du produit, sinon false
- step_down_pts_par_an : baisse de la barriere de rappel en points de pourcentage PAR AN (ex. 5), null s'il n'y a pas de step-down
- barriere_capital_pct : seuil en dessous duquel le capital est perdu a l'echeance, en % du niveau initial (ex. 60 si le capital est rembourse tant que l'indice ne baisse pas de plus de 40%)
- decrement_points_par_an : prelevement annuel en points d'indice si l'indice est a decrement fixe en points, sinon null
"""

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
        raise RuntimeError("cle MISTRAL_API_KEY absente des secrets Streamlit")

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


def _match_preset(name):
    key = re.sub(r"[^a-z0-9]", "", str(name or "").lower())
    for alias, preset in PRESET_ALIASES.items():
        if alias in key and preset in PRESET_TICKERS:
            return preset
    return None


def clean(raw: dict) -> dict:
    """Ne garde que des valeurs plausibles ; le reste devient None."""
    nature = NATURE_MAP.get(str(raw.get("type_coupon") or "").strip().lower())
    return {
        "sous_jacent": raw.get("sous_jacent") or None,
        "maturite_ans": _num(raw.get("maturite_ans"), 0.25, 40),
        "constatations_par_an": _num(raw.get("constatations_par_an"), 1, 12),
        "coupon_annuel_pct": _num(raw.get("coupon_annuel_pct"), 0, 100),
        "type_coupon": nature,
        "barriere_coupon_pct": _num(raw.get("barriere_coupon_pct"), 0, 200),
        "effet_memoire": raw.get("effet_memoire") if isinstance(raw.get("effet_memoire"), bool) else None,
        "barriere_rappel_pct": _num(raw.get("barriere_rappel_pct"), 0, 200),
        "premiere_constatation_rappel_ans": _num(raw.get("premiere_constatation_rappel_ans"), 0.0, 40),
        "step_down": raw.get("step_down") if isinstance(raw.get("step_down"), bool) else None,
        "step_down_pts_par_an": _num(raw.get("step_down_pts_par_an"), 0, 100),
        "barriere_capital_pct": _num(raw.get("barriere_capital_pct"), 0, 200),
        "decrement_points_par_an": _num(raw.get("decrement_points_par_an"), 0, 100000),
    }


def apply_to_state(prefix: str, d: dict):
    """Ecrit les valeurs lues dans les cles des widgets (avant leur creation)."""
    ss = st.session_state

    # Sous-jacent : preselection si reconnu, sinon a saisir a la main
    ss[f"{prefix}_mode"] = "Indice unique"
    preset = _match_preset(d["sous_jacent"])
    if preset:
        ss[f"{prefix}_preset"] = preset
        ss[f"{prefix}_ticker"] = PRESET_TICKERS[preset]
        _refresh_single(prefix)
    else:
        ss[f"{prefix}_preset"] = "Personnalise"
        ss[f"{prefix}_ticker"] = ""
    if d["decrement_points_par_an"]:
        ss[f"{prefix}_decpts"] = float(d["decrement_points_par_an"])

    if d["maturite_ans"] is not None:
        ss[f"{prefix}_mat"] = float(d["maturite_ans"])
    if d["constatations_par_an"]:
        target = 1.0 / d["constatations_par_an"]
        ss[f"{prefix}_freq"] = min(FREQ_STEP, key=lambda k: abs(FREQ_STEP[k] - target))
    if d["coupon_annuel_pct"] is not None:
        ss[f"{prefix}_cr_pct"] = float(d["coupon_annuel_pct"])
    if d["type_coupon"]:
        ss[f"{prefix}_cnat"] = d["type_coupon"]
    if d["barriere_coupon_pct"] is not None:
        ss[f"{prefix}_cbar_pct"] = float(d["barriere_coupon_pct"])
    if d["effet_memoire"] is not None:
        ss[f"{prefix}_cmem"] = d["effet_memoire"]
    if d["barriere_rappel_pct"] is not None:
        ss[f"{prefix}_abar_pct"] = float(d["barriere_rappel_pct"])
    if d["premiere_constatation_rappel_ans"] is not None:
        ss[f"{prefix}_fc"] = float(d["premiere_constatation_rappel_ans"])
    if d["step_down"] is not None:
        ss[f"{prefix}_usd"] = d["step_down"]
    if d["step_down_pts_par_an"] is not None:
        ss[f"{prefix}_sd_pct"] = float(d["step_down_pts_par_an"])
    if d["barriere_capital_pct"] is not None:
        ss[f"{prefix}_kbar_pct"] = float(d["barriere_capital_pct"])


def _summary_rows(d: dict):
    labels = [
        ("sous_jacent", "Sous-jacent", "{}"),
        ("maturite_ans", "Maturite", "{:g} ans"),
        ("constatations_par_an", "Constatations par an", "{:g}"),
        ("coupon_annuel_pct", "Coupon annuel", "{:g} %"),
        ("type_coupon", "Nature du coupon", "{}"),
        ("barriere_coupon_pct", "Barriere de coupon", "{:g} %"),
        ("effet_memoire", "Effet memoire", "{}"),
        ("barriere_rappel_pct", "Barriere de rappel", "{:g} %"),
        ("premiere_constatation_rappel_ans", "1re constatation de rappel", "{:g} an"),
        ("step_down", "Step-down", "{}"),
        ("step_down_pts_par_an", "Step-down", "{:g} pts/an"),
        ("barriere_capital_pct", "Barriere de capital", "{:g} %"),
        ("decrement_points_par_an", "Decrement", "{:g} points/an"),
    ]
    rows = []
    for key, label, fmt in labels:
        v = d.get(key)
        if v is None:
            rows.append((label, "non trouve"))
        elif isinstance(v, bool):
            rows.append((label, "oui" if v else "non"))
        else:
            rows.append((label, fmt.format(v)))
    return rows


# ------------------------------------------------------------------
# Composant
# ------------------------------------------------------------------
def brochure_uploader(prefix: str):
    """
    A appeler tout en haut du formulaire, AVANT les autres champs : les valeurs sont
    ecrites dans session_state avant la creation des widgets concernes.
    """
    f = st.file_uploader("Brochure PDF (remplit les champs automatiquement)",
                         type=["pdf"], key=f"{prefix}_pdf")
    sig_key = f"{prefix}_pdf_sig"
    if f is None:
        st.session_state.pop(sig_key, None)
        st.session_state.pop(f"{prefix}_pdf_data", None)
        st.session_state.pop(f"{prefix}_pdf_err", None)
        return

    sig = f"{f.name}-{f.size}"
    if st.session_state.get(sig_key) != sig:
        st.session_state[sig_key] = sig
        st.session_state.pop(f"{prefix}_pdf_err", None)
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
        st.error(f"Lecture impossible ({err}). Tu peux remplir les champs a la main.")
    elif data:
        st.success("Brochure lue, les champs sont remplis. Verifie-les avant de lancer l'analyse.")
        with st.expander("Valeurs lues dans la brochure"):
            st.dataframe(pd.DataFrame(_summary_rows(data), columns=["Champ", "Valeur lue"]),
                         hide_index=True, use_container_width=True)
