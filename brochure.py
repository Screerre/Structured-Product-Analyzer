"""
Upload d'une brochure PDF : lecture par Mistral (OCR) puis extraction des caracteristiques du
produit, qui remplissent le formulaire. Le CGP verifie avant de lancer l'analyse.

Principe : le formulaire doit refleter la brochure. Une information absente de la brochure ne
laisse pas une ancienne valeur par defaut : le champ est remis a un etat neutre.

LECTURE PAR BRIQUES
  La brochure n'est pas rangee dans une « famille de produit » : Mistral recoit le catalogue des
  briques du registre (registre.py) et renvoie les mecanismes qu'il reconnait, plus ceux qu'il ne
  reconnait pas. Un mecanisme sans brique est refuse et inscrit au journal : l'outil ne le devine pas.

TROIS GARDE-FOUS
  1. Controle numerique : le rendement annuel maximal imprime est compare a un majorant recalcule.
  2. Reformulation en francais : phrases produites par le CODE a partir des seuls champs lus, que le
     CGP relit face a la brochure.
  3. Double lecture : un second appel confronte la lecture au texte et liste les ecarts.

CONFIDENTIALITE : seules des brochures commerciales (documents publics) partent chez Mistral. Aucune
donnee client.
"""
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime

import pandas as pd
import streamlit as st

import registre
from compat import (FAMILIES, FAMILY_LABEL, UNDERLYINGS, UNDERLYING_LABEL, NO_RECALL_FAMILIES,
                    assess, resume_produit, check_printed_return)
from core.calendar import FREQ_STEP
from market.data_provider import PRESET_TICKERS
from ui_underlying import _refresh_single, mode_for

MODEL_OCR = "mistral-ocr-latest"
MODEL_CHAT = "mistral-large-latest"
MAX_CHARS = 60000
DOUBLE_LECTURE = True                      # second appel de verification (mettre False pour economiser)
JOURNAL_FILE = "journal_mecanismes.csv"    # best effort : le disque de Streamlit Cloud n'est pas durable

BASE_PROMPT = """Tu es un assistant qui lit des brochures commerciales de produits structures et en extrait les caracteristiques.
Reponds uniquement par un objet JSON avec exactement les cles ci-dessous. Si une information n'est pas dans le document, mets null. N'invente jamais de valeur.

Cles :
- sous_jacent : nom de l'indice, de l'action ou du taux (ex. "Euro Stoxx 50", "TEC 10 ans")
- maturite_ans : duree maximale du produit en annees (nombre)
- constatations_par_an : nombre de dates de constatation par an (1, 2, 4 ou 12 ; 252 si la constatation est quotidienne), null si les dates sont irregulieres
- dates_constatation_ans : liste des dates de constatation en annees depuis la constatation initiale quand elles sont IRREGULIERES (ex. [2, 4] pour un rappel possible a 2 ans et 4 ans). Si les dates sont regulieres (trimestrielles, semestrielles, annuelles), mets null et renseigne constatations_par_an
- coupon_annuel_pct : coupon exprime en % PAR AN du nominal (ex. 7.2). Si la brochure donne un coupon par periode (ex. 1,80% par trimestre), ramene-le a l'annuel (1,80 x 4 = 7.2).
- type_coupon : "conditionnel" (coupon verse a chaque date si le niveau respecte la condition, type Phoenix), "capitalise" (gain cumule par periode ecoulee et verse uniquement a la sortie, type Athena), "mis_en_reserve" (coupons mis de cote puis verses a la sortie) ou "garanti"
- barriere_coupon_pct : seuil de versement du coupon en cours de vie. En % du niveau initial (ex. 70) pour un produit actions ; pour un produit de taux, le niveau de taux lui-meme (ex. 4.0 pour 4,00 %). null si le coupon n'est pas conditionnel
- effet_memoire : true si les coupons non verses sont rattrapes ensuite, false si le coupon est conditionnel sans memoire, null sinon
- barriere_rappel_pct : seuil de remboursement anticipe automatique (meme unite que barriere_coupon_pct)
- premiere_constatation_rappel_ans : premiere date possible de rappel anticipe, en annees depuis la constatation initiale (ex. 1 ou 0.5)
- derniere_constatation_rappel_ans : derniere date (en annees depuis la constatation initiale) a laquelle le rappel anticipe est possible, quand il s'arrete AVANT l'echeance (ex. rappel de l'annee 1 a l'annee 5 pour un produit de 10 ans = 5), null si le rappel est possible jusqu'a l'echeance
- step_down : true si la barriere de rappel diminue regulierement au fil du temps, sinon false
- step_down_pts : baisse de la barriere de rappel en points de pourcentage A CHAQUE PALIER, null s'il n'y a pas de step-down
- step_down_periodicite : "mensuelle", "trimestrielle", "semestrielle" ou "annuelle", null si non precise
- step_down_derniere_ans : annee (depuis la constatation initiale) de la DERNIERE baisse de la barriere de rappel, quand la baisse s'arrete a une date precise (ex. dernier palier au trimestre 37 = 9.25 ans), null sinon
- barriere_rappel_plancher_pct : niveau auquel la barriere de rappel est ensuite fixee apres la derniere baisse (ex. 50), null sinon
- barriere_rappel_par_date : liste d'objets {"annee": nombre, "pct": nombre} quand la barriere de rappel est donnee date par date de maniere non reguliere (ex. [{"annee":2,"pct":105},{"annee":4,"pct":105}]), sinon null
- barriere_coupon_pas_pts : variation de la barriere de COUPON a chaque palier, en points (positif si elle baisse, NEGATIF si elle monte comme un escalier), null sinon
- barriere_coupon_pas_periodicite : "mensuelle", "trimestrielle", "semestrielle" ou "annuelle", null sinon
- protection_capital : true s'il existe une protection du capital a l'echeance, false si le capital est entierement expose, null si non precise
- barriere_capital_pct : seuil sous lequel le capital est perdu a l'echeance, en % du niveau initial. Mets 0 si le capital est integralement garanti. Si toute baisse entame le capital mais que la perte est plafonnee (ex. « perte limitee a 20 % »), mets 100 ici et 80 dans plancher_remboursement_pct. null sinon
- plancher_remboursement_pct : remboursement MINIMUM garanti a l'echeance meme en cas de forte baisse (ex. 80 pour « au minimum 80 % du capital »), null sinon
- participation_pct : taux de participation a la hausse a l'echeance en % (100 si l'investisseur recoit toute la hausse), null s'il n'y a pas de participation
- plafond_participation_pct : gain maximum permis par la participation, en % du nominal, null sinon
- barriere_gain_echeance_pct : seuil de l'indice a l'echeance au-dessus duquel le gain final (coupons capitalises) est verse, en % du niveau initial. null si non precise
- decrement_points_par_an : prelevement annuel en POINTS d'indice (ex. "50 points"), recopie le nombre tel qu'ecrit. null si le decrement est en pourcentage ou s'il n'y en a pas
- decrement_pct_par_an : prelevement annuel en POURCENTAGE du niveau de l'indice, null s'il n'y en a pas ou s'il est en points
- agregation : "unique" (un seul sous-jacent), "worst_of" (la performance retenue est celle de la PIRE valeur du panier), "best_of" (la meilleure valeur) ou "moyenne" (moyenne des valeurs)
- type_sous_jacent : "indice_actions", "action", "panier_pondere" (plusieurs valeurs ponderees formant un seul indice), "worst_of", "best_of", "fonds" (part d'un fonds, valeur liquidative), "taux" (TEC, CMS, Euribor, swap...) ou "autre"
- taux_reference : nom du taux de reference pour un produit de taux (ex. "CMS 10 ans", "TEC 10 ans"), null sinon
- niveau_initial_taux_pct : niveau du taux de reference a l'emission s'il est imprime, null sinon. Ne le deduis jamais
- sens_condition : "superieur" si la condition est « niveau superieur ou egal au seuil » (cas courant), "inferieur" si elle est « niveau inferieur ou egal au seuil » (nombreux produits de taux)
- fixing_initial_nb : nombre de releves dont la MOYENNE donne le niveau initial (ex. 5 jours, 28 releves hebdomadaires), null si le niveau initial est un cours unique
- fixing_initial_duree_ans : duree en annees sur laquelle ces releves sont etales, null si non precise
- moyenne_obs_nb : nombre de releves dont on fait la moyenne pour obtenir le niveau OBSERVE a une date de constatation, null s'il n'y a pas de moyenne
- moyenne_obs_fenetre_ans : duree en annees de la fenetre de moyenne qui precede la date, null sinon
- moyenne_obs_derniere_seulement : true si la moyenne ne s'applique qu'a la derniere date (fixing final moyenne), false si elle s'applique a chaque date, null sinon
- coupon_unique_sortie_pct : coupon INCONDITIONNEL verse UNE SEULE FOIS a la sortie (rappel ou echeance), en % du nominal (ex. 6 pour « coupon inconditionnel de 6 % verse en une seule fois »). Ce n'est PAS un coupon annuel. null s'il n'existe pas
- coupon_observe_depuis_ans : annee (depuis la constatation initiale) a partir de laquelle le coupon conditionnel est observe pour la premiere fois, quand les premieres periodes n'ont aucun coupon (ex. observation du trimestre 5 au trimestre 48 = 1.25), null si le coupon est observe des la premiere date
- barriere_coupon_degressive_depuis_ans : annee a partir de laquelle la barriere de COUPON baisse (elle est constante avant), null si elle ne baisse pas ainsi. Utilise barriere_coupon_pas_pts et barriere_coupon_pas_periodicite pour le pas, barriere_coupon_plancher_pct pour le plancher
- barriere_coupon_plancher_pct : niveau plancher de la barriere de coupon degressive, en %, null sinon
- prime_rappel_pct : prime forfaitaire (en % du nominal) versee au remboursement anticipe en plus du capital, quelle que soit la date (ex. 2 pour « prime de 2 % »), null sinon. Ce n'est pas un gain par periode ecoulee
- prime_remplace_coupon : true si cette prime est versee A LA PLACE du coupon de la date de sortie, false si elle s'y ajoute, null s'il n'y a pas de prime
- prime_echeance_pct : prime forfaitaire (en %) versee a l'echeance si le niveau final est au-dessus de prime_echeance_barriere_pct, null sinon
- prime_echeance_barriere_pct : seuil de niveau final (en % du niveau initial) au-dessus duquel la prime d'echeance est versee, null sinon
- famille_produit : "autocall" (remboursement anticipe AUTOMATIQUE selon un niveau), "rappel_emetteur" (l'emetteur decide de rembourser, produit callable), "rappel_coupons_cible" (remboursement anticipe quand la somme des coupons atteint un objectif, type target), "reverse_convertible" (coupon fixe, pas de rappel, remboursement selon le niveau final), "capital_garanti" (pas de rappel) ou "autre"
- barriere_continue : true si la barriere de perte en capital est surveillee en continu ou chaque jour, false si seulement a l'echeance, null sinon
- coupons_garantis_nb : nombre de premieres periodes dont le coupon est verse sans aucune condition, null sinon
- rappel_coupons_cible_pct : pour un produit target, somme de coupons (en %) qui declenche le rappel, null sinon
- rendement_annuel_max_pct : taux de rendement annuel MAXIMUM imprime dans la brochure (TRA ou TRAAB, ex. 4.94), null s'il n'est pas imprime
- briques : liste des identifiants du CATALOGUE ci-dessous qui decrivent les mecanismes de ce produit. N'utilise que des identifiants presents dans le catalogue, n'en invente jamais.
- mecanismes_non_reconnus : liste de phrases courtes (5 maximum) decrivant tout mecanisme qui CHANGE LE MONTANT VERSE OU REMBOURSE et qui n'a aucun equivalent dans le catalogue (levier, cliquet, effet airbag particulier...). N'y mets ni les frais, ni la fiscalite, ni l'emetteur, ni les avertissements de risque generiques. Liste vide s'il n'y en a pas.
- autres_mecanismes : liste de 5 phrases courtes maximum, UNIQUEMENT pour des particularites qui ne changent AUCUN montant verse ou rembourse (heure d'observation, source du fixing, delai de paiement, mentions juridiques). Tout ce qui change un montant (coupon, bonus, prime, gain, plafond, levier, remboursement) va dans mecanismes_non_reconnus s'il n'a pas de brique, JAMAIS ici. Liste vide sinon
REGLES SUR LES BRIQUES : un coupon inconditionnel verse UNE SEULE FOIS a la sortie (et non chaque periode) est CPN-13, jamais CPN-01. Un niveau de reference egal au plus bas (ou plus haut) de plusieurs cloture INITIALES est REF-08 ; REF-06 est reserve a un niveau qui evolue en cours de vie. Des coupons observes seulement a partir d'une certaine periode (les premieres periodes ne donnent rien) ajoutent CPN-14.
"""

VERIFY_PROMPT = """Tu verifies une lecture automatique de brochure. On te donne le texte de la brochure puis la lecture JSON.
Pour chaque valeur de la lecture qui CONTREDIT la brochure, ou pour chaque information importante presente dans la brochure mais lue comme null, ajoute un element a la liste.
Reponds uniquement par un objet JSON : {"ecarts": [{"champ": "...", "lu": "...", "brochure": "...", "extrait": "phrase courte de la brochure"}]}
Liste vide si la lecture est exacte. 8 ecarts maximum. Ne commente pas ce qui est correct.
Ne signale PAS comme ecart : un champ null quand l'information est portee par un autre champ (dates regulieres couvertes par constatations_par_an ; barriere de rappel decrite par step_down, step_down_pts, step_down_derniere_ans et barriere_rappel_plancher_pct)."""


# ------------------------------------------------------------------
# Sentinelles : filet de securite deterministe, independant du modele de langage.
# Un mecanisme qui change un montant et dont la brique manque BLOQUE le calcul (fail-closed).
# ------------------------------------------------------------------
AVG_INIT_LABEL = "Niveau initial calculé comme une moyenne de plusieurs relevés"
SENTINELLES = [
    (r"coupon inconditionnel[^.]{0,260}(remboursement anticip|[ée]ch[ée]ance|sortie)", "CPN-13",
     "Coupon inconditionnel versé en une seule fois à la sortie"),
    (r"plus bas des (trois|deux|quatre|cinq|\d+) (niveaux|cl[ôo]tures)|niveau de r[ée]f[ée]rence[^.]{0,80}plus bas|"
     r"(niveau|cours)[^.]{0,40}(de cl[ôo]ture )?(le )?plus (bas|haut)e? entre", "REF-08",
     "Niveau de référence égal au plus bas de plusieurs clôtures initiales"),
    (r"niveau le plus (haut|bas) (observ|enregistr|constat)|lookback", "REF-06",
     "Niveau de référence évoluant avec un plus haut ou un plus bas observé"),
    (r"au gr[ée] de l.[ée]metteur|rappel par l.[ée]metteur|callable", "RCL-06",
     "Rappel au gré de l'émetteur"),
    (r"livraison physique|remise d.actions|livr[ée]s? en actions", "RMB-08",
     "Remboursement par livraison physique"),
    (r"(niveau|cours|fixing)[ -]?(moyen )?initial[^.]{0,140}moyenne|moyenne[^.]{0,140}(niveau|cours|fixing) initial|niveau moyen initial|"
     r"(niveau|cours|fixing)[^.]{0,60}(correspond|d[ée]termin|[ée]gal|calcul)[^.]{0,80}moyenne[^.]{0,60}(cl[ôo]ture|hebdomadaire|jours? ouvr|relev|dates?)|"
     r"moyenne[^.]{0,220}dates? d.?[^.]{0,25}(constatation|[ée]valuation|d[ée]termination)[^.]{0,12}initiale?",
     None, AVG_INIT_LABEL),
    (r"barri[eè]re d[ée]gressive de versement|d[ée]gressive de versement du coupon|barri[eè]re de (versement|paiement) (de|du) coupon[^.]{0,80}d[ée]gressi", "CPN-15",
     "Barrière de coupon dégressive à partir d'une période donnée"),
    (r"effet de levier|cliquet", None, "Levier ou cliquet"),
]


def detect_sentinels(text: str):
    """Renvoie (briques ajoutées, phrases sans brique). Calcul sur le texte brut de la brochure."""
    flat = re.sub(r"\s+", " ", text or "")
    ids, libres = set(), []
    for pat, brick, label in SENTINELLES:
        if re.search(pat, flat, re.I):
            if brick:
                ids.add(brick)
            else:
                libres.append(label)
    return ids, libres


# Mots qui trahissent un effet sur les montants ; une phrase benigne les contient rarement
_PAYOFF_WORDS = re.compile(r"coupon|rembours|gain|prime|bonus|major[ée]|vers[ée]|capital|plafon|levier|"
                           r"participation|barri[eè]re|perte", re.I)
_BENIN = re.compile(r"niveau absolu|\d+ ?h ?\d*|heure|francfort|d[ée]cal[ée]|post[ée]rieur|date de paiement|"
                    r"jours? ouvr|source|publi", re.I)
_MOYENNE = re.compile(r"moyenne|moyenn[ée]|average|relev[ée]s? (hebdo|quotid|mensuel)", re.I)


# Seuil de perte en capital lu directement dans le texte (filet independant du modele de langage).
# Les brochures l'ecrivent soit en niveau (« 60 % du Niveau Initial »), soit en baisse (« baisse superieure a 40 % »).
_NUM = r"(\d+(?:[.,]\d+)?)"
_CAP_PATTERNS = [
    # « Seuil de perte en capital a l'echeance (-50% de performance ...) » : une baisse
    (rf"(?:seuil|barri[eè]re) de perte en capital[^.()]{{0,60}}\(\s*[-−–]\s*{_NUM} ?%", "baisse"),
    # « Barriere de perte en capital (60 %) » ou « ... a 60 % du niveau initial » : un niveau
    (rf"(?:seuil|barri[eè]re) de perte en capital[^.()]{{0,60}}\(\s*{_NUM} ?%\)", "niveau"),
    # A la date finale : « si l'indice ne subit pas de baisse strictement superieure a 50 % »
    (rf"(?:observation finale|constatation finale|[ée]valuation finale|[ée]ch[ée]ance)[^.]{{0,260}}?baisse (?:strictement )?(?:sup[ée]rieure|de plus) (?:à|de) {_NUM} ?%", "baisse"),
    (rf"(?:observation finale|constatation finale|[ée]valuation finale)[^.]{{0,260}}?(?:inf[ée]rieur|sup[ée]rieur)[^.]{{0,20}}?(?:à|a) {_NUM} ?% (?:de son|du) (?:niveau|cours)", "niveau"),
]


def detect_capital_barrier(text: str):
    """Niveaux (en % du niveau initial) trouves dans le texte comme seuil de perte en capital a l'echeance."""
    flat = re.sub(r"\s+", " ", text or "")
    out = set()
    for pat, kind in _CAP_PATTERNS:
        for m in re.finditer(pat, flat, re.I):
            v = float(m.group(1).replace(",", "."))
            lvl = 100.0 - v if kind == "baisse" else v
            if 0 < lvl < 100:
                out.add(round(lvl, 2))
    return sorted(out)


def split_autres(items):
    """(bénins, à promouvoir). Une phrase qui touche aux montants n'a pas le droit de rester « autre »."""
    benins, promus = [], []
    for s in items or []:
        if _MOYENNE.search(s) or (_PAYOFF_WORDS.search(s) and not _BENIN.search(s)):
            promus.append(s)
        else:
            benins.append(s)
    return benins, promus


def build_prompt() -> str:
    return (BASE_PROMPT + "\nCATALOGUE DES BRIQUES (id | nom | definition) :\n"
            + registre.catalogue_prompt() + "\n")


SD_PERIOD_MAP = {"mensuelle": "Chaque mois", "trimestrielle": "Chaque trimestre",
                 "semestrielle": "Chaque semestre", "annuelle": "Chaque année"}
NATURE_MAP = {"conditionnel": "conditional", "capitalise": "accrued", "garanti": "guaranteed",
              "mis_en_reserve": "reserve"}
SENS_MAP = {"superieur": "superieur", "inferieur": "inferieur"}
AGG_MAP = {"unique": "unique", "worst_of": "worst_of", "best_of": "best_of", "moyenne": "moyenne"}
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


def _json_from(resp) -> dict:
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


def extract_brochure(pdf_bytes: bytes, filename: str) -> dict:
    """PDF -> texte (OCR) -> JSON des caracteristiques du produit (+ double lecture)."""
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
        messages=[{"role": "system", "content": build_prompt()},
                  {"role": "user", "content": "Brochure :\n\n" + text}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    raw = _json_from(resp)

    if DOUBLE_LECTURE:
        try:
            vr = client.chat.complete(
                model=MODEL_CHAT,
                messages=[{"role": "system", "content": VERIFY_PROMPT},
                          {"role": "user", "content": "Brochure :\n\n" + text
                           + "\n\nLecture :\n" + json.dumps(raw, ensure_ascii=False)}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw["_ecarts"] = _json_from(vr).get("ecarts") or []
        except Exception as exc:                       # la double lecture est un plus, pas un prerequis
            raw["_ecarts_err"] = f"{type(exc).__name__}"
    raw["_sentinelles"] = detect_sentinels(text)
    raw["_cap_barrier"] = detect_capital_barrier(text)
    return raw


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


def _num_list(x, lo, hi, n=60):
    if not isinstance(x, list):
        return None
    out = []
    for v in x:
        f = _num(v, lo, hi)
        if f is not None:
            out.append(f)
    return sorted(set(out))[:n] or None


def _pairs(x, n=60):
    """[{"annee":2,"pct":105}, ...] -> [(2.0, 105.0), ...] trie par annee."""
    if not isinstance(x, list):
        return None
    out = []
    for e in x:
        if isinstance(e, dict):
            a, p = _num(e.get("annee"), 0, 60), _num(e.get("pct"), 0, 400)
        elif isinstance(e, (list, tuple)) and len(e) == 2:
            a, p = _num(e[0], 0, 60), _num(e[1], 0, 400)
        else:
            continue
        if a is not None and p is not None:
            out.append((a, p))
    return sorted(out)[:n] or None


def _brick_ids(x):
    """Identifiants lus par Mistral : on garde la forme, le registre tranchera (inconnu = refuse)."""
    if not isinstance(x, list):
        return []
    out = []
    for b in x:
        s = str(b or "").strip().upper()
        if re.fullmatch(r"[A-Z]{3}-\d{2}", s) and s not in out:
            out.append(s)
    return out[:60]


def _custom_preset_key() -> str:
    """Cle de la presélection « personnalisée » (ticker vide), orthographiée comme dans PRESET_TICKERS."""
    for k, v in PRESET_TICKERS.items():
        if not v:
            return k
    return next(iter(PRESET_TICKERS))


def _match_preset(name):
    key = re.sub(r"[^a-z0-9]", "", str(name or "").lower())
    for alias, preset in PRESET_ALIASES.items():
        if alias in key and preset in PRESET_TICKERS:
            return preset
    return None


def clean(raw: dict) -> dict:
    """Ne garde que des valeurs plausibles ; le reste devient None."""
    nature = NATURE_MAP.get(str(raw.get("type_coupon") or "").strip().lower().replace(" ", "_"))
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

    und = _enum(raw.get("type_sous_jacent"), UNDERLYINGS)
    agg = _enum(raw.get("agregation"), list(AGG_MAP))
    if agg in ("worst_of", "best_of") and und in (None, "indice_actions", "action", "panier_pondere"):
        und = agg                                      # worst-of lu dans l'agregation, pas dans le type
    sens = _enum(raw.get("sens_condition"), list(SENS_MAP))
    taux = und == "taux"

    pas_cpn = _num(raw.get("barriere_coupon_pas_pts"), -100, 100)
    per_cpn = _enum(raw.get("barriere_coupon_pas_periodicite"), list(SD_PERIOD_MAP))

    d = {
        "sous_jacent": raw.get("sous_jacent") or None,
        "maturite_ans": _num(raw.get("maturite_ans"), 0.25, 40),
        "constatations_par_an": _num(raw.get("constatations_par_an"), 1, 365),
        "dates_constatation_ans": _num_list(raw.get("dates_constatation_ans"), 0.01, 40),
        "coupon_annuel_pct": _num(raw.get("coupon_annuel_pct"), 0, 100),
        "type_coupon": nature,
        # Seuil de coupon et memoire n'ont de sens que pour un coupon conditionnel ; le seuil existe
        # aussi pour les coupons mis en reserve (conditionnels apres les periodes garanties).
        "barriere_coupon_pct": _num(raw.get("barriere_coupon_pct"), 0, 200) if nature in ("conditional", "reserve") else None,
        "effet_memoire": _bool(raw.get("effet_memoire")) if conditional else None,
        "barriere_rappel_pct": _num(raw.get("barriere_rappel_pct"), 0, 200),
        "premiere_constatation_rappel_ans": _num(raw.get("premiere_constatation_rappel_ans"), 0.0, 40),
        "derniere_constatation_rappel_ans": _num(raw.get("derniere_constatation_rappel_ans"), 0.01, 40),
        "step_down": step_down,
        "step_down_pts": sd_pts,
        "step_down_periodicite": (_enum(raw.get("step_down_periodicite"), list(SD_PERIOD_MAP))
                                  if step_down is not False else None),
        "barriere_rappel_par_date": _pairs(raw.get("barriere_rappel_par_date")),
        "step_down_derniere_ans": _num(raw.get("step_down_derniere_ans"), 0.1, 40),
        "barriere_rappel_plancher_pct": _num(raw.get("barriere_rappel_plancher_pct"), 0, 200),
        "coupon_unique_sortie_pct": _num(raw.get("coupon_unique_sortie_pct"), 0, 200) or None,
        "coupon_observe_depuis_ans": _num(raw.get("coupon_observe_depuis_ans"), 0.01, 40),
        "barriere_coupon_degressive_depuis_ans": _num(raw.get("barriere_coupon_degressive_depuis_ans"), 0.01, 40),
        "barriere_coupon_plancher_pct": _num(raw.get("barriere_coupon_plancher_pct"), 0, 200),
        "prime_rappel_pct": _num(raw.get("prime_rappel_pct"), 0, 200) or None,
        "prime_remplace_coupon": _bool(raw.get("prime_remplace_coupon")),
        "prime_echeance_pct": _num(raw.get("prime_echeance_pct"), 0, 200) or None,
        "prime_echeance_barriere_pct": _num(raw.get("prime_echeance_barriere_pct"), 0, 300),
        "barriere_coupon_pas_pts": pas_cpn if pas_cpn else None,
        "barriere_coupon_pas_periodicite": per_cpn if pas_cpn else None,
        "protection_capital": protection,
        "barriere_capital_pct": barrier_cap,
        "plancher_remboursement_pct": _num(raw.get("plancher_remboursement_pct"), 0, 100),
        "participation_pct": _num(raw.get("participation_pct"), 0, 1000) or None,
        "plafond_participation_pct": _num(raw.get("plafond_participation_pct"), 0, 1000) or None,
        "barriere_gain_echeance_pct": _num(raw.get("barriere_gain_echeance_pct"), 0, 200),
        "decrement_points_par_an": _num(raw.get("decrement_points_par_an"), 0, 100000),
        "decrement_pct_par_an": _num(raw.get("decrement_pct_par_an"), 0, 20),
        "agregation": agg,
        "famille_produit": _enum(raw.get("famille_produit"), FAMILIES),
        "type_sous_jacent": und,
        "taux_reference": (str(raw.get("taux_reference")).strip()[:60] if raw.get("taux_reference") else None),
        "niveau_initial_taux_pct": _num(raw.get("niveau_initial_taux_pct"), -5, 30) if taux else None,
        "sens_condition": sens,
        "fixing_initial_nb": _num(raw.get("fixing_initial_nb"), 1, 500),
        "fixing_initial_duree_ans": _num(raw.get("fixing_initial_duree_ans"), 0.001, 3),
        "moyenne_obs_nb": _num(raw.get("moyenne_obs_nb"), 1, 500),
        "moyenne_obs_fenetre_ans": _num(raw.get("moyenne_obs_fenetre_ans"), 0.001, 5),
        "moyenne_obs_derniere_seulement": _bool(raw.get("moyenne_obs_derniere_seulement")),
        "barriere_continue": _bool(raw.get("barriere_continue")),
        "coupons_garantis_nb": _num(raw.get("coupons_garantis_nb"), 0, 200),
        "rappel_coupons_cible_pct": _num(raw.get("rappel_coupons_cible_pct"), 0, 1000),
        "rendement_annuel_max_pct": _num(raw.get("rendement_annuel_max_pct"), -20, 100),
        "briques": _brick_ids(raw.get("briques")),
        "mecanismes_non_reconnus": _text_list(raw.get("mecanismes_non_reconnus")),
        "autres_mecanismes": _text_list(raw.get("autres_mecanismes")),
        "ecarts": [e for e in (raw.get("_ecarts") or []) if isinstance(e, dict)][:8],
    }
    # Filet de securite : sentinelles du texte brut + phrases « autres » qui touchent aux montants
    s_ids, s_libres = raw.get("_sentinelles") or (set(), [])
    d["briques"] = sorted(set(d["briques"]) | set(s_ids))
    benins, promus = split_autres(d["autres_mecanismes"])
    d["autres_mecanismes"] = benins
    inconnus = list(d["mecanismes_non_reconnus"])
    # Une moyenne initiale lue avec son nombre de relevés est executable (REF-02) ; sinon elle bloque
    if (d.get("fixing_initial_nb") or 0) > 1:
        s_libres = [x for x in s_libres if x != AVG_INIT_LABEL]
        promus = [p for p in promus if not (_MOYENNE.search(p) and re.search(r"initial|fixing", p, re.I))]
    # Une phrase deja couverte par un champ lu (coupon unique, prime) n'a plus a bloquer
    def _couverte(ph):
        if d.get("coupon_unique_sortie_pct") and re.search(r"inconditionnel|une seule fois|en une fois|forfaitaire", ph, re.I):
            return True
        if (d.get("prime_rappel_pct") or d.get("prime_echeance_pct")) and re.search(r"prime|bonus|en plus du capital|major", ph, re.I):
            return True
        if d.get("barriere_coupon_degressive_depuis_ans") and re.search(r"d[ée]gressi", ph, re.I):
            return True
        return False
    promus = [p_ for p_ in promus if not _couverte(p_)]
    for ph in list(s_libres) + promus:
        if ph not in inconnus:
            inconnus.append(ph)
    d["mecanismes_non_reconnus"] = inconnus[:8]
    # Barriere de perte en capital : controle direct dans le texte. Le seuil le plus bas cite autour de la date
    # finale est la barriere de perte (les seuils plus hauts sont ceux du gain ou du coupon).
    cands = [float(x) for x in (raw.get("_cap_barrier") or [])]
    if cands and d["famille_produit"] not in NO_RECALL_FAMILIES:
        k_txt = min(cands)
        lu_prot, lu_bar = d["protection_capital"], d["barriere_capital_pct"]
        if lu_bar is None or lu_prot is False:
            d["protection_capital"] = True
            d["barriere_capital_pct"] = k_txt
            d["ecarts"] = (d["ecarts"] + [{"champ": "barriere_capital_pct",
                "lu": "absente" if lu_bar is None else f"{lu_bar:g} %, sans protection",
                "brochure": f"{k_txt:g} % (appliqué)",
                "extrait": "Seuil de perte en capital relevé dans le texte de la brochure"}])[:8]
        elif lu_bar and all(abs(lu_bar - c) > 0.5 for c in cands):
            d["ecarts"] = (d["ecarts"] + [{"champ": "barriere_capital_pct", "lu": f"{lu_bar:g} %",
                "brochure": " ou ".join(f"{c:g} %" for c in cands),
                "extrait": "Le seuil lu ne figure pas dans le texte de la brochure : à vérifier"}])[:8]
    # Mecanismes executables SEULEMENT si leur champ a ete lu : sinon la sentinelle bloque
    manque = []
    if "CPN-13" in d["briques"] and not d["coupon_unique_sortie_pct"]:
        manque.append("Coupon inconditionnel unique à la sortie signalé par la brochure mais son montant n'a pas été lu")
    if "CPN-14" in d["briques"] and not d["coupon_observe_depuis_ans"]:
        manque.append("Coupon observé à partir d'une période donnée, date de début non lue")
    if "CPN-15" in d["briques"] and not (d["barriere_coupon_degressive_depuis_ans"] and d["barriere_coupon_pas_pts"]
                                          and d["barriere_coupon_pct"] is not None):
        manque.append("Barrière de coupon dégressive signalée par la brochure mais ses paramètres n'ont pas été lus")
    for ph in manque:
        if ph not in d["mecanismes_non_reconnus"]:
            d["mecanismes_non_reconnus"] = (d["mecanismes_non_reconnus"] + [ph])[:8]
    d["briques"] = sorted(set(d["briques"]) | ({"CPN-13"} if d["coupon_unique_sortie_pct"] else set())
                          | ({"CPN-14"} if d["coupon_observe_depuis_ans"] else set())
                          | ({"CPN-16"} if d["prime_rappel_pct"] else set())
                          | ({"RMB-10"} if d["prime_echeance_pct"] else set()))
    if d["prime_echeance_pct"] and d["prime_echeance_barriere_pct"] is None:
        d["mecanismes_non_reconnus"] = (d["mecanismes_non_reconnus"] + ["Prime à l'échéance : seuil non lu"])[:8]
    # Barriere de coupon constante puis degressive : tableau date par date
    if (d["barriere_coupon_degressive_depuis_ans"] and d["barriere_coupon_pas_pts"]
            and d["barriere_coupon_pct"] is not None):
        d["barriere_coupon_par_date"] = _build_coupon_schedule(d)
        d["barriere_coupon_pas_pts"] = None          # remplace le pas lineaire depuis la date 0
        d["barriere_coupon_pas_periodicite"] = None
        d["briques"] = sorted(set(d["briques"]) | {"CPN-15"})
    else:
        d["barriere_coupon_par_date"] = None
    # Une moyenne d'un seul releve n'est pas une moyenne
    if (d["moyenne_obs_nb"] or 0) <= 1:
        d["moyenne_obs_nb"] = None
    if (d["fixing_initial_nb"] or 0) <= 1:
        d["fixing_initial_nb"] = None
    # Barriere de rappel qui baisse regulierement puis se fixe a un plancher : on construit le tableau
    # date par date nous-memes (plus fiable que de demander les 40 lignes au modele)
    if (not d["barriere_rappel_par_date"] and d["step_down"] and d["step_down_pts"]
            and d["step_down_derniere_ans"] and d["barriere_rappel_pct"] is not None
            and d["premiere_constatation_rappel_ans"] is not None):
        d["barriere_rappel_par_date"] = _build_schedule(d)
    return d


def _build_coupon_schedule(d):
    """Barriere de coupon : constante, puis baisse de `pas` a chaque periode a partir d'une date, jusqu'a un plancher."""
    per = {"mensuelle": 1 / 12, "trimestrielle": 0.25, "semestrielle": 0.5, "annuelle": 1.0}.get(
        d.get("barriere_coupon_pas_periodicite"), 0.25)
    start = float(d["barriere_coupon_degressive_depuis_ans"])
    pas = float(d["barriere_coupon_pas_pts"])
    floor = d.get("barriere_coupon_plancher_pct")
    mat = float(d.get("maturite_ans") or 40)
    rows = [(0.0, float(d["barriere_coupon_pct"]))]
    lvl, t = float(d["barriere_coupon_pct"]), start
    while t <= mat + 1e-9 and len(rows) < 400:
        lvl = lvl - pas
        if floor is not None:
            lvl = max(lvl, float(floor))
        rows.append((round(t, 6), round(lvl, 6)))
        if floor is not None and lvl <= float(floor) + 1e-9:
            break
        t += per
    return rows


def _build_schedule(d: dict):
    period = {"mensuelle": 1 / 12, "trimestrielle": 0.25, "semestrielle": 0.5,
              "annuelle": 1.0}.get(d.get("step_down_periodicite"))
    if not period:
        return None
    first, last = float(d["premiere_constatation_rappel_ans"]), float(d["step_down_derniere_ans"])
    if last < first - 1e-9:
        return None
    rows, k = [], 0
    while first + k * period <= last + 1e-9 and k < 120:
        rows.append((round(first + k * period, 4), round(max(d["barriere_rappel_pct"] - k * d["step_down_pts"], 0.0), 4)))
        k += 1
    if d.get("barriere_rappel_plancher_pct") is not None:
        rows.append((round(first + k * period, 4), float(d["barriere_rappel_plancher_pct"])))
    return rows or None


# ------------------------------------------------------------------
# Journal des mecanismes inconnus
# ------------------------------------------------------------------
def log_unknown(d: dict, filename: str):
    """Inscrit les mecanismes sans brique : c'est la liste de ce qu'il reste a coder."""
    items = list(d.get("mecanismes_non_reconnus") or [])
    ids = registre.evaluate(set(d.get("briques") or []))["inconnues"]
    items += [f"brique inconnue {b}" for b in ids]
    if not items:
        return
    j = st.session_state.setdefault("journal_inconnus", [])
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    new = [{"date": stamp, "brochure": filename, "sous_jacent": d.get("sous_jacent") or "",
            "mecanisme": m} for m in items]
    j.extend(new)
    try:
        exists = os.path.exists(JOURNAL_FILE)
        with open(JOURNAL_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(new[0].keys()))
            if not exists:
                w.writeheader()
            w.writerows(new)
    except Exception:
        pass


# ------------------------------------------------------------------
# Application au formulaire
# ------------------------------------------------------------------
def apply_to_state(prefix: str, d: dict):
    """
    Ecrit les valeurs lues dans les cles des widgets (avant leur creation).
    Une information absente remet le champ a un etat neutre, pour que le formulaire reste coherent
    avec la brochure.
    """
    ss = st.session_state
    fam = d.get("famille_produit") or "autocall"
    und = d.get("type_sous_jacent") or "indice_actions"
    if fam == "rappel_emetteur":
        und = "taux"                 # le rappel de l'emetteur est pilote par un taux de marche (regle simplifiee)
    is_rate = und == "taux"
    ss[f"{prefix}_fam"] = fam
    ss[f"{prefix}_utype"] = und
    ss[f"{prefix}_mode"] = mode_for(und, fam)
    ss[f"{prefix}_agg"] = {"worst_of": "Worst-of", "best_of": "Best-of"}.get(und) or \
        {"worst_of": "Worst-of", "best_of": "Best-of"}.get(d.get("agregation")) or "Pondérée"

    # Sous-jacent : preselection si reconnu, sinon a saisir a la main
    if not is_rate:
        preset = _match_preset(d["sous_jacent"])
        if preset:
            ss[f"{prefix}_preset"] = preset
            ss[f"{prefix}_ticker"] = PRESET_TICKERS[preset]
            if ss[f"{prefix}_mode"] == "Indice unique":
                _refresh_single(prefix)
        else:
            ss[f"{prefix}_preset"] = _custom_preset_key()
            ss[f"{prefix}_ticker"] = ""
    # Decrement remis a zero quand la brochure n'en indique pas. Points : prime ; sinon % (fraction).
    pts = float(d["decrement_points_par_an"] or 0.0)
    ss[f"{prefix}_decpts"] = pts
    ss[f"{prefix}_decrate"] = 0.0 if pts > 0 else float(d.get("decrement_pct_par_an") or 0.0) / 100.0

    # Moyennes de niveaux : absentes de la brochure = pas de moyenne
    ni = d.get("fixing_initial_nb") or 0
    ss[f"{prefix}_avg_init_on"] = bool(ni > 1)
    if ni > 1:
        ss[f"{prefix}_avg_init_n"] = int(ni)
        ss[f"{prefix}_avg_init_dur"] = float(d.get("fixing_initial_duree_ans") or round(ni / 252.0, 4))
    no = d.get("moyenne_obs_nb") or 0
    ss[f"{prefix}_avg_obs_on"] = bool(no > 1 and d.get("moyenne_obs_fenetre_ans"))
    if ss[f"{prefix}_avg_obs_on"]:
        ss[f"{prefix}_avg_obs_n"] = int(no)
        ss[f"{prefix}_avg_obs_win"] = float(d["moyenne_obs_fenetre_ans"])
        ss[f"{prefix}_avg_obs_final"] = bool(d.get("moyenne_obs_derniere_seulement"))

    if d["maturite_ans"] is not None:
        ss[f"{prefix}_mat"] = float(d["maturite_ans"])
    if d.get("dates_constatation_ans"):
        ss[f"{prefix}_freq"] = "custom"
        ss[f"{prefix}_dates_txt"] = " ; ".join(f"{x:g}" for x in d["dates_constatation_ans"])
    elif d["constatations_par_an"]:
        target = 1.0 / d["constatations_par_an"]
        ss[f"{prefix}_freq"] = min(FREQ_STEP, key=lambda k: abs(FREQ_STEP[k] - target))
    if d["coupon_annuel_pct"] is not None:
        ss[f"{prefix}_cr_pct"] = float(d["coupon_annuel_pct"])
    if d["type_coupon"]:
        ss[f"{prefix}_cnat"] = d["type_coupon"]
    ss[f"{prefix}_gnb"] = int(d.get("coupons_garantis_nb") or 0)

    # Sens de la condition
    below = (d.get("sens_condition") == "inferieur") or fam == "rappel_emetteur"
    ss[f"{prefix}_dir"] = "below" if below else "above"

    # Seuils : niveaux de taux (absolus) ou % du niveau initial
    if is_rate:
        if d.get("niveau_initial_taux_pct") is not None:
            ss[f"{prefix}_ratelvl"] = float(d["niveau_initial_taux_pct"])
        if d["barriere_coupon_pct"] is not None:
            ss[f"{prefix}_cbar_rate"] = float(d["barriere_coupon_pct"])
        if fam == "rappel_emetteur" and d["coupon_annuel_pct"] is not None:
            ss[f"{prefix}_abar_rate"] = float(d["coupon_annuel_pct"])   # regle par defaut : taux de marche <= coupon
        elif d["barriere_rappel_pct"] is not None:
            ss[f"{prefix}_abar_rate"] = float(d["barriere_rappel_pct"])
    else:
        if d["barriere_coupon_pct"] is not None:
            ss[f"{prefix}_cbar_pct"] = float(d["barriere_coupon_pct"])
        if d["barriere_rappel_pct"] is not None:
            ss[f"{prefix}_abar_pct"] = float(d["barriere_rappel_pct"])
    ss[f"{prefix}_cmem"] = bool(d["effet_memoire"]) if d["effet_memoire"] is not None else False
    if d["premiere_constatation_rappel_ans"] is not None:
        ss[f"{prefix}_fc"] = float(d["premiere_constatation_rappel_ans"])
    elif d.get("dates_constatation_ans"):
        ss[f"{prefix}_fc"] = float(min(d["dates_constatation_ans"]))

    # Pas de rappel / rappel sur cible
    ss[f"{prefix}_norec"] = fam in NO_RECALL_FAMILIES
    cible = d.get("rappel_coupons_cible_pct")
    ss[f"{prefix}_tgt_on"] = bool(cible is not None or fam == "rappel_coupons_cible")
    if cible is not None:
        ss[f"{prefix}_tgt_pct"] = float(cible)

    # Step-down : absent de la brochure = pas de step-down
    usd = bool(d["step_down"]) if d["step_down"] is not None else False
    ss[f"{prefix}_usd"] = usd
    if usd and d["step_down_pts"] is not None:
        ss[f"{prefix}_sd_pct"] = float(d["step_down_pts"])
    ss[f"{prefix}_sdper"] = SD_PERIOD_MAP.get(d.get("step_down_periodicite"), "Chaque année")

    # Barrieres de rappel date par date
    sched = d.get("barriere_rappel_par_date")
    ss[f"{prefix}_sched_on"] = bool(sched)
    if sched:
        ss[f"{prefix}_sched_df"] = pd.DataFrame({"À partir de l'année": [a for a, _ in sched],
                                                 "Barrière de rappel (%)": [p for _, p in sched]})
    # Barriere de coupon evolutive
    pas = d.get("barriere_coupon_pas_pts")
    ss[f"{prefix}_cbev"] = bool(pas)
    if pas:
        ss[f"{prefix}_cbstep"] = float(pas)
        ss[f"{prefix}_cbper"] = SD_PERIOD_MAP.get(d.get("barriere_coupon_pas_periodicite"), "Chaque année")

    # Protection du capital : seulement si la brochure le precise
    if d["protection_capital"] is not None:
        ss[f"{prefix}_kon"] = d["protection_capital"]
    if d["barriere_capital_pct"] is not None:
        ss[f"{prefix}_kbar_pct"] = float(d["barriere_capital_pct"])
    pl = d.get("plancher_remboursement_pct")
    ss[f"{prefix}_floor_on"] = pl is not None
    if pl is not None:
        ss[f"{prefix}_floor_pct"] = float(pl)
    pp = d.get("participation_pct")
    ss[f"{prefix}_part_on"] = bool(pp)
    if pp:
        ss[f"{prefix}_part_pct"] = float(pp)
    pc = d.get("plafond_participation_pct")
    ss[f"{prefix}_pcap_on"] = bool(pp and pc)
    if pp and pc:
        ss[f"{prefix}_pcap_pct"] = float(pc)

    # Barriere de gain a l'echeance (Athena) : cochee seulement si elle differe de la barriere de capital
    gb = d.get("barriere_gain_echeance_pct")
    cb = d.get("barriere_capital_pct")
    ss[f"{prefix}_gon"] = bool(gb is not None and d["type_coupon"] == "accrued"
                               and (cb is None or gb > cb + 1e-9))
    if gb is not None:
        ss[f"{prefix}_gbar_pct"] = float(gb)

    # Particularites du contrat lues dans la brochure (CPN-13, CPN-14, CPN-15, CPN-16, RMB-10)
    x = {}
    if d.get("coupon_unique_sortie_pct"):
        x["lump"] = float(d["coupon_unique_sortie_pct"]) / 100.0
    if d.get("coupon_observe_depuis_ans"):
        x["first_obs"] = float(d["coupon_observe_depuis_ans"])
    if d.get("barriere_coupon_par_date"):
        x["c_sched"] = [(float(a_), float(p_)) for a_, p_ in d["barriere_coupon_par_date"]]
    if d.get("prime_rappel_pct"):
        x["rec_bonus"] = float(d["prime_rappel_pct"]) / 100.0
        x["bonus_repl"] = bool(d.get("prime_remplace_coupon"))
    if d.get("prime_echeance_pct") and d.get("prime_echeance_barriere_pct") is not None:
        x["fb"] = [(float(d["prime_echeance_barriere_pct"]) / 100.0, float(d["prime_echeance_pct"]) / 100.0)]
        x["bonus_repl"] = bool(d.get("prime_remplace_coupon"))
    if d.get("derniere_constatation_rappel_ans") and d.get("maturite_ans") and \
            d["derniere_constatation_rappel_ans"] < d["maturite_ans"] - 1e-9:
        x["last_call"] = float(d["derniere_constatation_rappel_ans"])
    ss[f"{prefix}_x"] = x

    # Corrections du CGP : remises a zero a chaque nouvelle lecture
    ss[f"{prefix}_briques"] = list(d.get("briques") or [])
    ss[f"{prefix}_neutre"] = False


def _summary_rows(d: dict):
    labels = [
        ("sous_jacent", "Sous-jacent", "{}"),
        ("type_sous_jacent", "Type de sous-jacent", "{}"),
        ("agregation", "Agrégation du panier", "{}"),
        ("taux_reference", "Taux de référence", "{}"),
        ("niveau_initial_taux_pct", "Niveau initial du taux", "{:g} %"),
        ("maturite_ans", "Maturité", "{:g} ans"),
        ("constatations_par_an", "Constatations par an", "{:g}"),
        ("dates_constatation_ans", "Dates de constatation (années)", "{}"),
        ("coupon_annuel_pct", "Coupon annuel", "{:g} %"),
        ("type_coupon", "Nature du coupon", "{}"),
        ("coupons_garantis_nb", "Premiers coupons garantis", "{:g}"),
        ("barriere_coupon_pct", "Seuil de coupon", "{:g}"),
        ("barriere_coupon_pas_pts", "Évolution du seuil de coupon par palier", "{:g} points"),
        ("effet_memoire", "Effet mémoire", "{}"),
        ("sens_condition", "Sens de la condition", "{}"),
        ("barriere_rappel_pct", "Seuil de rappel", "{:g}"),
        ("barriere_rappel_par_date", "Seuils de rappel par date", "{}"),
        ("premiere_constatation_rappel_ans", "1re constatation de rappel", "{:g} an"),
        ("step_down", "Step-down", "{}"),
        ("step_down_pts", "Step-down", "{:g} points par palier"),
        ("step_down_periodicite", "Périodicité du step-down", "{}"),
        ("rappel_coupons_cible_pct", "Cible de coupons cumulés", "{:g} %"),
        ("protection_capital", "Protection du capital", "{}"),
        ("barriere_capital_pct", "Barrière de capital", "{:g} %"),
        ("plancher_remboursement_pct", "Remboursement minimal à l'échéance", "{:g} %"),
        ("participation_pct", "Participation à la hausse", "{:g} %"),
        ("plafond_participation_pct", "Plafond de la participation", "{:g} %"),
        ("barriere_gain_echeance_pct", "Barrière du gain à l'échéance", "{:g} %"),
        ("derniere_constatation_rappel_ans", "Dernière date de rappel (année)", "{:g}"),
        ("coupon_unique_sortie_pct", "Coupon unique versé à la sortie", "{:g} %"),
        ("coupon_observe_depuis_ans", "Coupon observé à partir de l'année", "{:g}"),
        ("barriere_coupon_degressive_depuis_ans", "Barrière de coupon dégressive à partir de l'année", "{:g}"),
        ("barriere_coupon_plancher_pct", "Plancher de la barrière de coupon", "{:g} %"),
        ("prime_rappel_pct", "Prime au remboursement anticipé", "{:g} %"),
        ("prime_echeance_pct", "Prime à l'échéance", "{:g} %"),
        ("decrement_points_par_an", "Décrément", "{:g} points/an"),
        ("decrement_pct_par_an", "Décrément", "{:g} %/an"),
        ("fixing_initial_nb", "Relevés du niveau initial (moyenne)", "{:g}"),
        ("moyenne_obs_nb", "Relevés par niveau observé (moyenne)", "{:g}"),
        ("moyenne_obs_fenetre_ans", "Fenêtre de la moyenne observée", "{:g} an"),
        ("famille_produit", "Famille de produit", "{}"),
        ("barriere_continue", "Barrière de capital surveillée en continu", "{}"),
        ("rendement_annuel_max_pct", "Rendement annuel maximal imprimé", "{:g} %"),
        ("briques", "Briques du registre reconnues", "{}"),
        ("mecanismes_non_reconnus", "Mécanismes sans brique", "{}"),
        ("autres_mecanismes", "Autres mécanismes relevés", "{}"),
    ]
    rows = []
    for key, label, fmt in labels:
        v = d.get(key)
        if key == "famille_produit" and v:
            v = FAMILY_LABEL.get(v, v)
        elif key == "type_sous_jacent" and v:
            v = UNDERLYING_LABEL.get(v, v)
        if key in ("autres_mecanismes", "mecanismes_non_reconnus"):
            rows.append((label, " ; ".join(v) if v else "aucun"))
        elif key == "briques":
            rows.append((label, ", ".join(v) if v else "aucune lue"))
        elif key == "dates_constatation_ans":
            rows.append((label, ", ".join(f"{x:g}" for x in v) if v else "non trouvé"))
        elif key == "barriere_rappel_par_date":
            rows.append((label, " ; ".join(f"an {a:g} : {p:g} %" for a, p in v) if v else "non trouvé"))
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


def _sync_form(prefix: str):
    """Callback des listes de correction : aligne le formulaire sur la famille et le type choisis."""
    ss = st.session_state
    fam = ss.get(f"{prefix}_fam") or "autocall"
    und = ss.get(f"{prefix}_utype") or "indice_actions"
    if fam == "rappel_emetteur":
        ss[f"{prefix}_utype"] = und = "taux"
    ss[f"{prefix}_mode"] = mode_for(und, fam)
    ss[f"{prefix}_agg"] = {"worst_of": "Worst-of", "best_of": "Best-of"}.get(und, "Pondérée")
    ss[f"{prefix}_norec"] = fam in NO_RECALL_FAMILIES
    if fam == "rappel_coupons_cible":
        ss[f"{prefix}_tgt_on"] = True


def _render_assessment(a: dict, data: dict):
    if a["level"] == "bloque":
        st.error(f"Produit non modélisé : {a['title']}")
        for m in a["blocking"]:
            st.markdown(f"- {m}")
        st.caption("Aucun calcul n'est lancé : l'outil préfère ne rien afficher plutôt qu'un chiffre faux. "
                   "Si la lecture automatique s'est trompée, corrige-la dans le bloc ci-dessous. "
                   "Le mécanisme manquant est inscrit au journal.")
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


def _render_checks(checked: dict, data: dict):
    """Reformulation en francais, controle du rendement imprime, ecarts de la double lecture."""
    with st.expander("Ce que l'outil a compris (à comparer à la brochure)", expanded=False):
        for ligne in resume_produit(checked):
            st.markdown(f"- {ligne}")
        st.caption("Phrases produites par le code à partir des seules valeurs lues. Si une phrase "
                   "ne correspond pas à la brochure, corrige le champ dans le formulaire.")
    niveau, msg = check_printed_return(checked)
    if niveau == "alerte":
        st.warning(msg)
    elif niveau == "ok":
        st.caption(msg)
    ecarts = data.get("ecarts") or []
    if ecarts:
        st.warning("Double lecture : écarts signalés entre la lecture et le texte de la brochure, à vérifier.")
        st.dataframe(pd.DataFrame([{"Champ": e.get("champ", ""), "Lu": e.get("lu", ""),
                                    "Brochure": e.get("brochure", ""), "Extrait": e.get("extrait", "")}
                                   for e in ecarts]), hide_index=True, use_container_width=True)
    elif DOUBLE_LECTURE and data.get("_checked_ok"):
        st.caption("Double lecture : aucun écart signalé.")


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
                raw = extract_brochure(f.getvalue(), f.name)
                data = clean(raw)
                data["_checked_ok"] = bool(DOUBLE_LECTURE and "_ecarts" in raw)
                apply_to_state(prefix, data)
                log_unknown(data, f.name)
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
        ss.setdefault(f"{prefix}_briques", list(data.get("briques") or []))
        ss.setdefault(f"{prefix}_neutre", False)

        banner = st.container()          # reserve en haut, rempli apres les corrections
        with st.expander("Corriger la lecture du produit"):
            st.selectbox("Famille de produit", FAMILIES, format_func=lambda k: FAMILY_LABEL[k],
                         key=f"{prefix}_fam", on_change=_sync_form, args=(prefix,))
            st.selectbox("Type de sous-jacent", UNDERLYINGS, format_func=lambda k: UNDERLYING_LABEL[k],
                         key=f"{prefix}_utype", on_change=_sync_form, args=(prefix,))
            known = registre.bricks()
            opts = sorted(set(known) | set(ss[f"{prefix}_briques"]))
            st.multiselect("Briques retenues par la lecture", opts,
                           format_func=lambda b: registre.label(b), key=f"{prefix}_briques",
                           help="Briques du registre reconnues dans la brochure. Retire celle qui ne "
                                "correspond pas au produit ; un identifiant absent du registre bloque le calcul.")
            if data.get("mecanismes_non_reconnus"):
                st.checkbox("Je confirme avoir vérifié la brochure : ces mécanismes n'existent pas ou ne changent pas le remboursement",
                            key=f"{prefix}_neutre",
                            help="À cocher seulement après avoir vérifié la brochure : sinon le calcul reste bloqué.")
            st.caption("À modifier si la lecture automatique s'est trompée : le verdict ci-dessus "
                       "est recalculé avec ton choix.")

        checked = dict(data)
        checked["famille_produit"] = ss[f"{prefix}_fam"]
        checked["type_sous_jacent"] = ss[f"{prefix}_utype"]
        checked["briques"] = list(ss[f"{prefix}_briques"])
        checked["mecanismes_confirmes_neutres"] = bool(ss.get(f"{prefix}_neutre"))
        a = assess(checked, max_obs=_max_obs_per_year())
        ss[f"{prefix}_assess"] = a

        with banner:
            _render_assessment(a, data)
            if (a["level"] != "bloque" and checked["type_sous_jacent"] in ("indice_actions", "action")
                    and data.get("sous_jacent") and not _match_preset(data["sous_jacent"])):
                st.warning(f"Sous-jacent « {data['sous_jacent']} » non reconnu : choisis-le ou saisis "
                           f"son ticker et sa volatilité dans le formulaire ci-dessous.")
            _render_checks(checked, data)
        with st.expander("Valeurs lues dans la brochure"):
            st.dataframe(pd.DataFrame(_summary_rows(data), columns=["Champ", "Valeur lue"]),
                         hide_index=True, use_container_width=True)

    j = st.session_state.get("journal_inconnus")
    if j:
        with st.expander(f"Journal des mécanismes inconnus ({len(j)})"):
            df = pd.DataFrame(j)
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Télécharger le journal (CSV)", df.to_csv(index=False).encode("utf-8"),
                               "journal_mecanismes.csv", "text/csv", key=f"{prefix}_dl_journal")
