"""
Contrôle de compatibilité d'un produit avec ce que l'outil sait réellement modéliser.

Pas de dépendance à Streamlit : fonctions pures, testables seules.

Le verdict ne repose plus sur des « familles de produits » mais sur les BRIQUES du registre
(registre.py) : chaque mécanisme lu dans la brochure est ramené à une ou plusieurs briques, et
chaque brique a un statut (supportée, approximée, à faire). Un mécanisme sans brique est
refusé et inscrit au journal, jamais deviné.

Trois niveaux :
  * "ok"     : toutes les briques sont exécutées exactement par le moteur
  * "approx" : le produit est calculé, mais une ou plusieurs règles sont approchées
  * "bloque" : une brique manque ou une combinaison n'est pas gérée, aucun calcul n'est lancé
               (un chiffre faux est pire qu'aucun chiffre)
"""
from __future__ import annotations

import registre

FAMILIES = ["autocall", "rappel_emetteur", "rappel_coupons_cible",
            "reverse_convertible", "capital_garanti", "autre"]
FAMILY_LABEL = {
    "autocall": "Autocall (rappel automatique)",
    "rappel_emetteur": "Rappel au gré de l'émetteur (callable)",
    "rappel_coupons_cible": "Rappel sur coupons cumulés (target)",
    "reverse_convertible": "Reverse convertible (sans rappel)",
    "capital_garanti": "Capital garanti sans rappel",
    "autre": "Autre produit",
}

UNDERLYINGS = ["indice_actions", "action", "panier_pondere", "worst_of", "best_of", "fonds", "taux", "autre"]
UNDERLYING_LABEL = {
    "indice_actions": "Indice actions",
    "action": "Action",
    "panier_pondere": "Panier pondéré",
    "worst_of": "Panier worst-of (pire valeur)",
    "best_of": "Panier best-of (meilleure valeur)",
    "fonds": "Fonds (valeur liquidative)",
    "taux": "Taux (TEC, Euribor, CMS...)",
    "autre": "Autre",
}

# Familles sans rappel automatique : le formulaire coche « Pas de rappel anticipé »
NO_RECALL_FAMILIES = ("reverse_convertible", "capital_garanti")


def _fr(x) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{float(x):g}".replace(".", ",")


def _pct(x) -> str:
    return f"{_fr(x)} %"


_UND_SHORT = {"indice_actions": "indice actions", "action": "action", "panier_pondere": "panier pondéré",
              "worst_of": "panier worst-of", "best_of": "panier best-of", "fonds": "fonds", "taux": "taux",
              "autre": "sous-jacent non classé"}


def describe(d: dict) -> str:
    """Titre court du produit reconnu."""
    fam = d.get("famille_produit") or "autocall"
    und = "taux" if fam == "rappel_emetteur" else (d.get("type_sous_jacent") or "indice_actions")

    if fam == "autocall":
        nat = d.get("type_coupon")
        if nat == "conditional":
            base = "Autocall Phoenix (coupon conditionnel, " + \
                   ("avec mémoire" if d.get("effet_memoire") else "sans mémoire") + ")"
        elif nat == "accrued":
            base = "Autocall Athena (coupon capitalisé)"
        elif nat == "reserve":
            base = "Autocall à coupons mis en réserve"
        elif nat == "guaranteed":
            base = "Autocall à coupon garanti"
        else:
            base = "Autocall"
        if d.get("step_down") or d.get("barriere_rappel_par_date"):
            base += " à barrière de rappel évolutive"
    else:
        base = FAMILY_LABEL.get(fam, "Produit")

    parts = [base, "sur " + _UND_SHORT.get(und, "sous-jacent")]
    if d.get("maturite_ans"):
        parts.append(f"{_fr(d['maturite_ans'])} ans")
    return ", ".join(parts)


# ======================================================================
# Lecture -> briques
# ======================================================================
def derive_bricks(d: dict) -> set:
    """Briques du registre déduites des champs lus dans la brochure (jamais devinées)."""
    ids = set()
    und = d.get("type_sous_jacent")
    agg = d.get("agregation")
    ref = str(d.get("taux_reference") or "").lower()

    if und == "taux":
        ids.add("UND-06" if ("cms" in ref or "swap" in ref) else
                "UND-07" if ("tec" in ref or "oat" in ref) else "UND-08")
        ids.add("MOD-03")
    elif und == "action":
        ids.add("UND-01")
    elif und == "indice_actions":
        ids.add("UND-02")
    elif und == "panier_pondere":
        ids.add("BKT-05")
    elif und == "worst_of":
        ids.add("BKT-02")
    elif und == "best_of":
        ids.add("BKT-03")
    elif und == "fonds":
        ids.add("UND-11")
    elif und == "autre":
        ids.add("UND-99")                      # absent du registre : mécanisme inconnu
    if agg == "worst_of":
        ids.add("BKT-02")
    elif agg == "best_of":
        ids.add("BKT-03")
    elif agg == "moyenne":
        ids.add("BKT-04")

    if d.get("decrement_points_par_an"):
        ids.add("RET-05")
    if d.get("decrement_pct_par_an"):
        ids.add("RET-06")

    n = d.get("constatations_par_an")
    if d.get("dates_constatation_ans"):
        ids.add("CAL-06")
    elif n:
        n = float(n)
        for k, brick in ((252, "CAL-01"), (12, "CAL-02"), (4, "CAL-03"), (2, "CAL-04"), (1, "CAL-05")):
            if abs(n - k) < 1e-9 or (k == 252 and n > 52):
                ids.add(brick)
                break

    nat = d.get("type_coupon")
    if nat == "guaranteed":
        ids.add("CPN-01")
    elif nat == "conditional":
        ids.add("CPN-03" if d.get("effet_memoire") else "CPN-02")
    elif nat == "accrued":
        ids.add("CPN-04")
    elif nat == "reserve":
        ids.add("CPN-06")
    if d.get("coupons_garantis_nb"):
        ids.add("CPN-09")
    if d.get("coupon_unique_sortie_pct"):
        ids.add("CPN-13")
    if d.get("coupon_observe_depuis_ans"):
        ids.add("CPN-14")
    if d.get("barriere_coupon_par_date"):
        ids.add("CPN-15")
    if d.get("prime_rappel_pct"):
        ids.add("CPN-16")
    if d.get("prime_echeance_pct"):
        ids.add("RMB-10")

    if d.get("barriere_rappel_par_date"):
        ids.add("LVL-05")
    elif d.get("step_down"):
        ids.add("LVL-02" if d.get("step_down_periodicite") else "LVL-03")
    pas = d.get("barriere_coupon_pas_pts")
    if pas:
        ids.add("LVL-06")
        if pas < 0:
            ids.add("LVL-04")

    below = d.get("sens_condition") == "inferieur"
    if below:
        ids.add("DIR-02")

    fam = d.get("famille_produit") or "autocall"
    if fam == "rappel_emetteur":
        ids.add("RCL-06")
    elif fam == "rappel_coupons_cible" or d.get("rappel_coupons_cible_pct") is not None:
        ids.add("RCL-08")
    elif fam == "autocall" and d.get("barriere_rappel_pct") is not None:
        if und in ("worst_of", "best_of") or agg in ("worst_of", "best_of"):
            ids.add("RCL-05")
        elif below and und == "taux":
            ids.add("RCL-09")
        else:
            ids.add("RCL-02" if (d.get("step_down") or d.get("barriere_rappel_par_date")) else "RCL-01")
        if nat == "accrued":
            ids.add("RCL-03")

    prot, kb = d.get("protection_capital"), d.get("barriere_capital_pct")
    if prot is False or (kb is not None and kb > 0):
        ids.add("RMB-02")
    elif prot is True and kb == 0:
        ids.add("RMB-01")
    gb = d.get("barriere_gain_echeance_pct")
    if gb is not None and nat == "accrued" and (kb is None or gb > kb + 1e-9):
        ids.add("RMB-03")
    if d.get("participation_pct"):
        ids.add("RMB-05")
    if d.get("plancher_remboursement_pct") is not None:
        ids.add("RMB-04")

    if d.get("barriere_continue") is True:
        ids.add("CAL-10")
    if (d.get("fixing_initial_nb") or 0) > 1:
        ids.add("REF-02")
    if (d.get("moyenne_obs_nb") or 0) > 1:
        ids.add("REF-04" if d.get("moyenne_obs_derniere_seulement") else "REF-05")
    return ids


# ======================================================================
# Verdict
# ======================================================================
def assess(d: dict, max_obs: float = 252.0) -> dict:
    """
    Évalue un produit lu dans une brochure (dict nettoyé par brochure.clean, éventuellement
    corrigé à la main par le CGP).

    Clés optionnelles de `d` pilotées par le CGP :
      briques                       liste d'identifiants lus par Mistral (ou corrigés)
      mecanismes_non_reconnus       phrases décrivant un mécanisme sans brique
      mecanismes_confirmes_neutres  True si le CGP certifie qu'ils ne changent pas le remboursement
    """
    fam = d.get("famille_produit")
    und = d.get("type_sous_jacent")
    blocking: list = []
    approx: list = []
    notes: list = []

    # ---------------- Briques ----------------
    ids = derive_bricks(d)
    read = [b for b in (d.get("briques") or []) if isinstance(b, str)]
    ids |= {b.strip().upper() for b in read}
    verdict = registre.evaluate(ids)
    for m in verdict["bloquantes"]:
        blocking.append(f"Mécanisme non géré par le moteur : {m}.")
    for bid in verdict["inconnues"]:
        blocking.append(f"Brique « {bid} » absente du registre : mécanisme inconnu de l'outil.")
    if und == "autre" and "UND-99" not in verdict["inconnues"]:
        blocking.append("Type de sous-jacent non classé : choisis-le dans le bloc de correction.")
    if fam == "autre":
        blocking.append("Famille de produit non classée : choisis-la dans le bloc de correction.")

    inconnus = [m for m in (d.get("mecanismes_non_reconnus") or []) if m]
    if inconnus and not d.get("mecanismes_confirmes_neutres"):
        blocking.append("Mécanisme lu dans la brochure mais sans brique dans le registre : "
                        + " ; ".join(inconnus)
                        + ". Il peut changer le remboursement : l'outil ne le devine pas.")
    elif inconnus:
        notes.append("Mécanismes sans brique, déclarés sans effet sur le remboursement par le CGP : "
                     + " ; ".join(inconnus))

    # ---------------- Combinaisons non gérées ----------------
    multi = und in ("worst_of", "best_of", "panier_pondere") or d.get("agregation") in ("worst_of", "best_of", "moyenne")
    avg = (d.get("fixing_initial_nb") or 0) > 1 or (d.get("moyenne_obs_nb") or 0) > 1
    if d.get("decrement_points_par_an") and multi and und != "panier_pondere":
        blocking.append("Décrément en points combiné à un panier worst-of, best-of ou moyenne : le décrément en "
                        "points se définit sur le niveau d'un indice, pas sur plusieurs valeurs.")
    if d.get("decrement_points_par_an") and und == "panier_pondere" and avg:
        blocking.append("Décrément en points combiné à un panier pondéré et à une moyenne de niveaux : "
                        "combinaison non gérée.")
    if und == "taux" and (d.get("decrement_points_par_an") or d.get("decrement_pct_par_an") or avg or multi):
        blocking.append("Sous-jacent de taux combiné à un décrément, une moyenne de niveaux ou un panier : "
                        "combinaison non gérée.")
    if (d.get("rappel_coupons_cible_pct") is not None or fam == "rappel_coupons_cible") and d.get("type_coupon") == "accrued":
        blocking.append("Rappel sur coupons cumulés avec un coupon versé seulement à la sortie : la cible ne "
                        "peut jamais être atteinte avant la sortie, la structure est incohérente.")
    if und == "taux" and ((d.get("barriere_capital_pct") or 0) > 0 or d.get("participation_pct")):
        blocking.append("Produit de taux avec barrière de perte en capital ou participation à la hausse : "
                        "l'outil ne gère que les produits de taux à capital garanti à l'échéance.")
    if d.get("barriere_continue") is True and und == "taux":
        blocking.append("Surveillance continue d'un taux : non gérée.")

    # ---------------- Approximations (seulement si le produit est calculable) ----------------
    if not blocking:
        for m in verdict["approchees"]:
            approx.append(m + ".")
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
        if fam == "rappel_emetteur":
            approx.append(
                "Rappel au gré de l'émetteur : sa décision est simulée par une règle simplifiée (rappel si le "
                "taux de marché passe sous un seuil). Ce n'est pas une prévision de son comportement. Un coupon bien "
                "supérieur au taux de marché est rappelé dès la première date possible : le résultat dépend "
                "entièrement du seuil choisi.")

    if d.get("decrement_pct_par_an") is not None:
        notes.append(f"Décrément de {_fr(d['decrement_pct_par_an'])} % par an lu dans la "
                     f"brochure, reporté dans le champ « Décrément (%/an) ».")
    if (not blocking and d.get("protection_capital") is None
            and d.get("barriere_capital_pct") is None and fam not in NO_RECALL_FAMILIES):
        notes.append("Barrière de perte en capital non trouvée dans la brochure : la valeur du "
                     "formulaire est conservée, à vérifier avant de lancer l'analyse.")
    if d.get("step_down") and not d.get("step_down_periodicite"):
        notes.append("Périodicité du step-down non trouvée dans la brochure : « Chaque année » retenu, "
                     "à vérifier dans le menu du formulaire.")
    if und == "panier_pondere":
        notes.append("Panier pondéré : construis-le dans le mode « Panier construit » du sous-jacent.")
    if und in ("worst_of", "best_of"):
        notes.append("Panier worst-of ou best-of : saisis les valeurs du panier dans le mode « Panier construit ».")
    if und == "taux":
        notes.append("Taux de référence : saisis son niveau actuel (jamais deviné par l'outil) et vérifie la "
                     "volatilité et le retour à la moyenne du modèle de taux.")
    autres = d.get("autres_mecanismes") or []
    if autres:
        notes.append("Autres mécanismes relevés dans la brochure, non vérifiés par l'outil : "
                     + " ; ".join(autres))

    level = "bloque" if blocking else ("approx" if approx else "ok")
    return {"level": level, "title": describe(d), "blocking": blocking,
            "approx": approx, "notes": notes, "bricks": sorted(ids)}


# ======================================================================
# Reformulation en français (déterministe : produite par le code, pas par l'IA)
# ======================================================================
_FREQ_FR = {252: "quotidienne", 12: "mensuelle", 4: "trimestrielle", 2: "semestrielle", 1: "annuelle"}


def resume_produit(d: dict) -> list:
    """
    Phrases décrivant le produit tel que l'outil l'a compris. Le CGP les relit face à la
    brochure : c'est le garde-fou contre une mauvaise lecture. Générées par le code à partir
    des seuls champs lus, rien n'est ajouté.
    """
    out = []
    und = d.get("type_sous_jacent")
    cmp_ = "≤" if d.get("sens_condition") == "inferieur" else "≥"
    nom = d.get("sous_jacent") or "le sous-jacent"

    if und in ("worst_of", "best_of") or d.get("agregation") in ("worst_of", "best_of"):
        qui = "la pire" if (und == "worst_of" or d.get("agregation") == "worst_of") else "la meilleure"
        out.append(f"Sous-jacent : panier ({nom}). La performance retenue à chaque date est celle de {qui} valeur.")
    elif und == "taux":
        out.append(f"Sous-jacent : taux de référence ({d.get('taux_reference') or nom}). Les seuils sont des niveaux de taux.")
    else:
        out.append(f"Sous-jacent : {nom}.")
    if d.get("decrement_points_par_an"):
        out.append(f"Décrément de {_fr(d['decrement_points_par_an'])} points d'indice par an.")
    elif d.get("decrement_pct_par_an"):
        out.append(f"Décrément de {_fr(d['decrement_pct_par_an'])} % par an.")
    if (d.get("fixing_initial_nb") or 0) > 1:
        out.append(f"Niveau initial = moyenne de {_fr(d['fixing_initial_nb'])} relevés.")
    if "REF-08" in (d.get("briques") or []):
        out.append("Niveau de référence = plus bas (ou plus haut) de plusieurs relevés : "
                   "saisis le niveau de référence réel, déjà fixé, comme niveau initial.")
    if (d.get("moyenne_obs_nb") or 0) > 1:
        fin = " (à la dernière date seulement)" if d.get("moyenne_obs_derniere_seulement") else " (à chaque date)"
        out.append(f"Niveau observé = moyenne de {_fr(d['moyenne_obs_nb'])} relevés sur "
                   f"{_fr(d.get('moyenne_obs_fenetre_ans') or 0)} an{fin}.")

    mat = d.get("maturite_ans")
    if d.get("dates_constatation_ans"):
        dates = ", ".join(_fr(x) for x in d["dates_constatation_ans"])
        out.append(f"Durée maximale {_fr(mat) if mat else '?'} ans. Constatations aux années : {dates}.")
    elif d.get("constatations_par_an"):
        n = float(d["constatations_par_an"])
        fr = _FREQ_FR.get(int(round(n)), f"{_fr(n)} fois par an")
        out.append(f"Durée maximale {_fr(mat) if mat else '?'} ans. Constatation {fr}.")
    elif mat:
        out.append(f"Durée maximale {_fr(mat)} ans.")

    c = d.get("coupon_annuel_pct")
    nat = d.get("type_coupon")
    if c is not None and nat:
        base = f"{_fr(c)} % par an"
        if nat == "conditional":
            s = f"Coupon de {base}, versé à chaque date si le niveau est {cmp_} {_pct(d['barriere_coupon_pct'])}" \
                if d.get("barriere_coupon_pct") is not None else f"Coupon de {base}, versé sous condition"
            s += " ; les coupons manqués sont rattrapés plus tard (mémoire)." if d.get("effet_memoire") \
                else " ; les coupons manqués sont perdus (pas de mémoire)."
            out.append(s)
        elif nat == "accrued":
            out.append(f"Gain de {base}, capitalisé et versé uniquement à la sortie (rappel ou échéance).")
        elif nat == "reserve":
            out.append(f"Coupon de {base} mis en réserve, versé à la sortie.")
        else:
            out.append(f"Coupon de {base} versé sans condition.")
        if d.get("coupons_garantis_nb"):
            out.append(f"Les {_fr(d['coupons_garantis_nb'])} premiers coupons sont versés sans condition.")
        if d.get("barriere_coupon_pas_pts"):
            out.append(f"La barrière de coupon évolue de {_fr(d['barriere_coupon_pas_pts'])} points par palier.")
        if d.get("coupon_unique_sortie_pct"):
            out.append(f"Un coupon inconditionnel de {_fr(d['coupon_unique_sortie_pct'])} % est versé une seule fois à la sortie.")
        if d.get("coupon_observe_depuis_ans"):
            out.append(f"Le coupon conditionnel n'est observé qu'à partir de l'année {_fr(d['coupon_observe_depuis_ans'])}.")
        if d.get("barriere_coupon_par_date"):
            out.append(f"La barrière de coupon est constante puis baisse à partir de l'année {_fr(d['barriere_coupon_degressive_depuis_ans'])}.")
        if d.get("prime_rappel_pct"):
            out.append(f"Une prime de {_fr(d['prime_rappel_pct'])} % est versée au remboursement anticipé"
                       + (" à la place du coupon." if d.get("prime_remplace_coupon") else " en plus du coupon."))
        if d.get("prime_echeance_pct"):
            out.append(f"Une prime de {_fr(d['prime_echeance_pct'])} % est versée à l'échéance si le niveau final est au-dessus de {_fr(d['prime_echeance_barriere_pct'])} %.")

    fam = d.get("famille_produit")
    if fam in NO_RECALL_FAMILIES:
        out.append("Pas de remboursement anticipé.")
    elif fam == "rappel_emetteur":
        out.append("Remboursement anticipé au gré de l'émetteur (décision non automatique).")
    elif d.get("rappel_coupons_cible_pct") is not None or fam == "rappel_coupons_cible":
        t = d.get("rappel_coupons_cible_pct")
        out.append("Remboursement anticipé dès que la somme des coupons atteint "
                   f"{_pct(t) if t is not None else 'la cible'}.")
    elif d.get("barriere_rappel_pct") is not None or d.get("barriere_rappel_par_date"):
        fc = d.get("premiere_constatation_rappel_ans")
        s = "Remboursement anticipé automatique"
        if fc is not None:
            s += f" à partir de {_fr(fc)} an"
        if d.get("barriere_rappel_par_date"):
            sch = d["barriere_rappel_par_date"]
            if len(sch) > 6:
                s += (f", si le niveau est {cmp_} à la barrière, qui évolue de {_pct(sch[0][1])} "
                      f"(année {_fr(sch[0][0])}) à {_pct(sch[-1][1])} (à partir de l'année {_fr(sch[-1][0])}), "
                      f"en {len(sch)} paliers.")
            else:
                lig = " ; ".join(f"à partir de l'année {_fr(a)} : {_pct(p)}" for a, p in sch)
                s += f", si le niveau est {cmp_} à la barrière ({lig})."
        else:
            s += f", si le niveau est {cmp_} {_pct(d['barriere_rappel_pct'])}"
            if d.get("step_down") and d.get("step_down_pts") is not None:
                per = d.get("step_down_periodicite") or "annuelle"
                s += f" (la barrière baisse de {_fr(d['step_down_pts'])} points, périodicité {per})"
            s += "."
        out.append(s)

    prot, kb = d.get("protection_capital"), d.get("barriere_capital_pct")
    pl = d.get("plancher_remboursement_pct")
    part = d.get("participation_pct")
    if prot is False:
        out.append("Pas de protection du capital : toute baisse à l'échéance est supportée.")
    elif kb is not None and kb == 0:
        out.append("Capital intégralement remboursé à l'échéance.")
    elif kb is not None:
        s = f"À l'échéance, perte en capital si le niveau est sous {_pct(kb)}"
        if pl is not None:
            s += f", avec un remboursement minimal de {_pct(pl)}"
        out.append(s + ".")
    if part:
        cap = d.get("plafond_participation_pct")
        out.append(f"Participation à la hausse de {_fr(part)} % à l'échéance"
                   + (f", plafonnée à {_fr(cap)} %." if cap else "."))
    gb = d.get("barriere_gain_echeance_pct")
    if gb is not None and nat == "accrued":
        out.append(f"Le gain n'est versé à l'échéance que si le niveau est ≥ {_pct(gb)}.")
    return out


# ======================================================================
# Contrôle numérique : rendement annuel maximal imprimé
# ======================================================================
def max_annual_return(d: dict):
    """
    Rendement annuel brut le plus favorable : sortie à la première date de rappel possible,
    tous les coupons versés. None si le produit n'a pas de rappel calculable.
    C'est un MAJORANT du rendement net affiché dans les brochures (frais déduits).
    """
    c = d.get("coupon_annuel_pct")
    if c is None:
        return None
    fc = d.get("premiere_constatation_rappel_ans")
    if fc is None and d.get("dates_constatation_ans"):
        fc = min(d["dates_constatation_ans"])
    if fc is None and d.get("constatations_par_an"):
        fc = 1.0 / float(d["constatations_par_an"])
    t = d.get("maturite_ans") if d.get("famille_produit") in NO_RECALL_FAMILIES else fc
    if not t or t <= 0:
        return None
    cibl = d.get("rappel_coupons_cible_pct")
    gain = (cibl / 100.0) if cibl is not None else (c / 100.0) * t
    if cibl is not None:
        t = max(t, 1e-9)
    return ((1.0 + gain) ** (1.0 / t) - 1.0) * 100.0


def check_printed_return(d: dict):
    """
    Compare le rendement annuel maximal imprimé dans la brochure (net de frais) au majorant
    recalculé (brut). Un chiffre imprimé SUPÉRIEUR au brut signale une erreur de lecture.
    Retourne (niveau, message) avec niveau "ok", "alerte" ou None.
    """
    printed = d.get("rendement_annuel_max_pct")
    calc = max_annual_return(d)
    if printed is None or calc is None:
        return None, None
    if printed > calc + 0.30:
        return "alerte", (f"Rendement annuel maximal imprimé : {_fr(round(printed, 2))} % ; recalculé à partir "
                          f"des paramètres lus : {_fr(round(calc, 2))} % brut. Le chiffre imprimé ne peut pas "
                          f"dépasser le brut : un paramètre a probablement été mal lu (coupon, date de rappel).")
    return "ok", (f"Rendement annuel maximal imprimé : {_fr(round(printed, 2))} % ; recalculé brut à partir "
                  f"des paramètres lus : {_fr(round(calc, 2))} %. Le chiffre imprimé ne dépasse pas le brut, "
                  f"ce qui est attendu (frais, calendrier de paiement) : la lecture n'est pas contredite.")
