"""
Contrôle de compatibilité d'un produit avec ce que l'outil sait réellement modéliser.

Pas de dépendance à Streamlit : fonctions pures, testables seules.

Trois niveaux :
  * "ok"     : le produit entre dans le périmètre du moteur
  * "approx" : le produit est calculé, mais une ou plusieurs règles sont approchées
  * "bloque" : le produit est hors périmètre, aucun calcul n'est lancé (un chiffre faux
               est pire qu'aucun chiffre)
"""
from __future__ import annotations

FAMILIES = ["autocall", "rappel_emetteur", "rappel_coupons_cible",
            "reverse_convertible", "capital_garanti", "autre"]
FAMILY_LABEL = {
    "autocall": "Autocall (rappel automatique)",
    "rappel_emetteur": "Rappel au gré de l'émetteur (callable)",
    "rappel_coupons_cible": "Rappel sur coupons cumulés (target)",
    "reverse_convertible": "Reverse convertible",
    "capital_garanti": "Capital garanti sans rappel",
    "autre": "Autre produit",
}

UNDERLYINGS = ["indice_actions", "action", "panier_pondere", "worst_of", "taux", "autre"]
UNDERLYING_LABEL = {
    "indice_actions": "Indice actions",
    "action": "Action",
    "panier_pondere": "Panier pondéré",
    "worst_of": "Panier worst-of",
    "taux": "Taux (TEC, Euribor, CMS...)",
    "autre": "Autre",
}

_FAMILY_BLOCK = {
    "rappel_emetteur": (
        "Rappel au gré de l'émetteur : la sortie dépend d'une décision de l'émetteur et non d'un "
        "niveau de marché. L'outil ne modélise que le rappel automatique."),
    "rappel_coupons_cible": (
        "Rappel déclenché par la somme des coupons versés (produit target) : mécanisme que le "
        "moteur ne gère pas."),
    "reverse_convertible": (
        "Reverse convertible : pas de rappel automatique, structure que le moteur ne gère pas."),
    "capital_garanti": (
        "Capital garanti sans rappel automatique : structure que le moteur ne gère pas."),
    "autre": "Famille de produit que le moteur ne gère pas.",
}


def _fr(x) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{float(x):g}".replace(".", ",")


def _pct(x) -> str:
    return f"{_fr(x)} %"


_UND_SHORT = {"indice_actions": "indice actions", "action": "action", "panier_pondere": "panier pondéré",
              "worst_of": "panier worst-of", "taux": "taux", "autre": "sous-jacent non classé"}


def describe(d: dict) -> str:
    """Titre court du produit reconnu."""
    fam = d.get("famille_produit") or "autocall"
    und = d.get("type_sous_jacent") or "indice_actions"

    if fam == "autocall":
        nat = d.get("type_coupon")
        if nat == "conditional":
            base = "Autocall Phoenix (coupon conditionnel, " + \
                   ("avec mémoire" if d.get("effet_memoire") else "sans mémoire") + ")"
        elif nat == "accrued":
            base = "Autocall Athena (coupon capitalisé)"
        elif nat == "guaranteed":
            base = "Autocall à coupon garanti"
        else:
            base = "Autocall"
        if d.get("step_down"):
            base += " à barrière dégressive"
    else:
        base = FAMILY_LABEL.get(fam, "Produit")

    parts = [base, "sur " + _UND_SHORT.get(und, "sous-jacent")]
    if d.get("maturite_ans"):
        parts.append(f"{_fr(d['maturite_ans'])} ans")
    return ", ".join(parts)


def assess(d: dict, max_obs: float = 12.0) -> dict:
    """
    Évalue un produit lu dans une brochure (dict nettoyé par brochure.clean, éventuellement
    corrigé à la main par le CGP).

    max_obs : nombre maximal de constatations par an que le moteur sait représenter.
    """
    fam = d.get("famille_produit")
    und = d.get("type_sous_jacent")
    blocking: list[str] = []
    approx: list[str] = []
    notes: list[str] = []

    # ---------------- Hors périmètre ----------------
    if fam in _FAMILY_BLOCK:
        blocking.append(_FAMILY_BLOCK[fam])
    if d.get("rappel_coupons_cible_pct") is not None and fam != "rappel_coupons_cible":
        blocking.append(_FAMILY_BLOCK["rappel_coupons_cible"])

    if und == "taux":
        nom = d.get("sous_jacent")
        blocking.append(
            "Sous-jacent de taux" + (f" ({nom})" if nom else "") + " : l'outil simule des actions "
            "ou des indices actions (mouvement brownien géométrique). Un taux ne se modélise pas "
            "ainsi : il peut être négatif et revient vers une moyenne.")
    elif und == "worst_of":
        blocking.append(
            "Panier worst-of : la performance retenue est celle de la pire valeur, ce que le moteur "
            "ne gère pas. Le mode « Panier construit » est un panier pondéré, ce n'est pas la même "
            "chose.")

    # ---------------- Approximations (seulement si le produit est calculable) ----------------
    if not blocking:
        gain = d.get("barriere_gain_echeance_pct")
        cap = d.get("barriere_capital_pct")
        if gain is not None and cap is not None and abs(gain - cap) > 1e-9:
            lo, hi = sorted((gain, cap))
            approx.append(
                f"Deux barrières à l'échéance : gain à partir de {_pct(gain)}, perte en capital "
                f"sous {_pct(cap)}. Le moteur n'en utilise qu'une seule ({_pct(cap)}). Entre "
                f"{_pct(lo)} et {_pct(hi)} la brochure rembourse le capital sans gain, alors que "
                f"l'outil verse le gain : la probabilité de gain est surestimée.")

        n_obs = d.get("constatations_par_an")
        if n_obs and float(n_obs) > max_obs + 1e-9:
            approx.append(
                f"Constatation à {_fr(n_obs)} dates par an dans la brochure, l'outil "
                f"en gère au maximum {_fr(max_obs)} : la probabilité de rappel est sous-estimée "
                f"et les durées de vie sont allongées.")

        if d.get("barriere_continue") is True:
            approx.append(
                "Barrière de capital surveillée en continu : l'outil ne la regarde qu'aux dates "
                "de constatation et à l'échéance, la probabilité de perte est sous-estimée.")

        garantis = d.get("coupons_garantis_nb")
        if garantis:
            approx.append(
                f"Les {_fr(garantis)} premiers coupons sont versés sans condition : l'outil ne "
                f"gère pas cette règle, le coupon moyen est sous-estimé.")

    if d.get("decrement_pct_par_an") is not None:
        notes.append(f"Décrément de {_fr(d['decrement_pct_par_an'])} % par an lu dans la "
                     f"brochure, reporté dans le champ « Décrément (%/an) ».")
    if (not blocking and d.get("protection_capital") is None
            and d.get("barriere_capital_pct") is None):
        notes.append("Barrière de perte en capital non trouvée dans la brochure : la valeur du "
                     "formulaire est conservée, à vérifier avant de lancer l'analyse.")
    if und == "panier_pondere":
        notes.append("Panier pondéré : construis-le dans le mode « Panier construit » du sous-jacent.")
    autres = d.get("autres_mecanismes") or []
    if autres:
        notes.append("Autres mécanismes relevés dans la brochure, non vérifiés par l'outil : "
                     + " ; ".join(autres))

    level = "bloque" if blocking else ("approx" if approx else "ok")
    return {"level": level, "title": describe(d), "blocking": blocking,
            "approx": approx, "notes": notes}
