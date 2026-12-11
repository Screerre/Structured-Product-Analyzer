"""Onglet Synthese : lecture d'un export de portefeuille (Excel ou CSV) et vue globale des encours.

Tout est lu localement dans l'application : aucune donnee client n'est envoyee a un service externe.
"""
import io
import re
import unicodedata

import numpy as np
import pandas as pd

# Noms de colonnes acceptes (compares apres normalisation : minuscules, sans accents ni ponctuation)
SYN = {
    "enveloppe": {"enveloppe", "poche", "contrat", "compte"},
    "isin": {"isin"},
    "libelle": {"libelle", "libele", "support", "designation", "nom"},
    "classe": {"classedactifs", "classedactif", "classe", "assetclass"},
    "type": {"typedesupport", "typesupport", "type"},
    "quantite": {"quantite", "nombre", "nbparts", "nombredeparts"},
    "pru": {"prixdachatpru", "prixdachat", "pru", "prixderevient"},
    "cours": {"coursactuel", "cours", "prixactuel"},
    "val_achat": {"valeurdachat", "montantinvesti"},
    "val_act": {"valeuractuelle", "valorisation", "encours", "valeurdemarche"},
}


def _norm(v) -> str:
    s = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _num(s: pd.Series) -> pd.Series:
    t = (s.astype(str)
         .str.replace(r"[\s  €]", "", regex=True)
         .str.replace(",", ".", regex=False))
    return pd.to_numeric(t, errors="coerce")


def _nan_series(index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=float)


def _text(out: pd.DataFrame, key: str, default: str) -> pd.Series:
    if key not in out.columns:
        return pd.Series(default, index=out.index)
    s = out[key]
    s = s.where(s.notna(), default).astype(str).str.strip()
    return s.where(s != "", default)


def _find_header(raw: pd.DataFrame, limit: int = 40):
    for i in range(min(len(raw), limit)):
        norms = {_norm(v) for v in raw.iloc[i].tolist() if pd.notna(v)}
        if (norms & SYN["libelle"]) and (norms & (SYN["val_act"] | SYN["cours"])):
            return i
    return None


def _read_raw(name: str, data: bytes) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        for enc in ("utf-8-sig", "latin-1"):
            try:
                raw = pd.read_csv(io.BytesIO(data), header=None, sep=None, engine="python",
                                  encoding=enc, dtype=object)
            except Exception:
                continue
            if _find_header(raw) is not None:
                return raw
        raise ValueError("colonnes « Libelle » et « Valeur actuelle » (ou « Cours actuel ») introuvables")
    xls = pd.ExcelFile(io.BytesIO(data))
    for sheet in xls.sheet_names:
        raw = xls.parse(sheet, header=None, dtype=object)
        if _find_header(raw) is not None:
            return raw
    raise ValueError("colonnes « Libelle » et « Valeur actuelle » (ou « Cours actuel ») introuvables")


def parse_portfolio(name: str, data: bytes):
    """Retourne (DataFrame normalise, liste d'avertissements)."""
    raw = _read_raw(name, data)
    h = _find_header(raw)
    cols = {}
    for j, v in enumerate(raw.iloc[h].tolist()):
        n = _norm(v) if pd.notna(v) else ""
        for key, syn in SYN.items():
            if key not in cols and n in syn:
                cols[key] = j
                break

    body = raw.iloc[h + 1:].reset_index(drop=True)
    out = pd.DataFrame({k: body.iloc[:, j] for k, j in cols.items()})
    warns = []

    # On retire les lignes de titre (libelle vide) et de total / sous-total
    lib_norm = out["libelle"].astype(str).map(_norm)
    keep = out["libelle"].notna() & ~lib_norm.str.match(r"^(soustotal|total$|totalgeneral|totalportefeuille|totalenveloppe)")
    out = out[keep].copy()

    q = _num(out["quantite"]) if "quantite" in out.columns else _nan_series(out.index)
    c = _num(out["cours"]) if "cours" in out.columns else _nan_series(out.index)
    p = _num(out["pru"]) if "pru" in out.columns else _nan_series(out.index)
    va = _num(out["val_act"]) if "val_act" in out.columns else _nan_series(out.index)
    va = va.fillna(q * c)
    if "quantite" not in out.columns and "val_act" not in out.columns and va.isna().all() and c.notna().any():
        va = c.copy()
        warns.append("pas de quantite ni de valeur actuelle : le cours actuel est utilise comme valeur de la ligne.")
    vachat = _num(out["val_achat"]) if "val_achat" in out.columns else _nan_series(out.index)
    vachat = vachat.fillna(q * p)
    if "quantite" not in out.columns and vachat.isna().all() and p.notna().any():
        vachat = p.copy()

    isin = _text(out, "isin", "")
    isin = isin.where(~isin.str.lower().isin(["n/a", "nan", "none"]), "")

    res = pd.DataFrame({
        "Client": re.sub(r"\.[A-Za-z0-9]+$", "", name),
        "Enveloppe": _text(out, "enveloppe", "Enveloppe unique"),
        "ISIN": isin,
        "Libelle": out["libelle"].astype(str).str.strip(),
        "Classe": _text(out, "classe", "Non classe"),
        "Type": _text(out, "type", ""),
        "Valeur_achat": vachat,
        "Valeur_actuelle": va,
    })
    res["Plus_value"] = res["Valeur_actuelle"] - res["Valeur_achat"]

    bad = res["Valeur_actuelle"].isna() | (res["Valeur_actuelle"] <= 0)
    if bad.any():
        warns.append(f"{int(bad.sum())} ligne(s) ignoree(s) : valeur actuelle absente ou nulle.")
    res = res[~bad].reset_index(drop=True)
    if res.empty:
        raise ValueError("aucune ligne exploitable")
    if "classe" not in cols:
        warns.append("colonne « Classe d'actifs » absente : toutes les lignes sont « Non classe ».")
    return res, warns


def _eur(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " €"


def synthese_tab():
    import streamlit as st
    import plotly.express as px
    from charts import BLACK, ACCENT, GREEN, SLATE, TEXT, FONT

    palette = [ACCENT, GREEN, "#7C8CDE", "#4FB3BF", SLATE, "#B084CC", "#5C8FB5", "#A3B8C8",
               "#3E7C9C", "#8FA6B8"]

    st.markdown("Vue globale des **encours** d'un client, a partir de l'export de son portefeuille.")
    files = st.file_uploader("Export du portefeuille (Excel ou CSV), un fichier par client",
                             type=["xlsx", "csv"], accept_multiple_files=True, key="syn_files")
    st.caption("Le fichier est lu dans l'application : aucune donnee n'est envoyee a un service externe.")
    if not files:
        return

    frames, notes = [], []
    for f in files:
        try:
            df, w = parse_portfolio(f.name, f.getvalue())
        except Exception as e:
            st.error(f"{f.name} : lecture impossible ({type(e).__name__} : {e})")
            continue
        frames.append(df)
        notes += [f"{f.name} : {x}" for x in w]
    if not frames:
        return
    for n in notes:
        st.warning(n)
    data = pd.concat(frames, ignore_index=True)

    multi = data["Client"].nunique() > 1
    scope = "Tous les clients"
    if multi:
        scope = st.selectbox("Client", ["Tous les clients"] + sorted(data["Client"].unique()),
                             key="syn_client")
        if scope != "Tous les clients":
            data = data[data["Client"] == scope].reset_index(drop=True)

    total = float(data["Valeur_actuelle"].sum())
    m = data["Valeur_achat"].notna()
    achat = float(data.loc[m, "Valeur_achat"].sum())
    pv = float(data.loc[m, "Valeur_actuelle"].sum()) - achat
    pv_pct = (pv / achat) if achat > 0 else None

    k = st.columns(5)
    k[0].metric("Encours total", _eur(total))
    k[1].metric("Plus-value latente", _eur(pv),
                delta=(f"{pv_pct * 100:+.1f} %" if pv_pct is not None else None))
    k[2].metric("Lignes", f"{len(data)}")
    k[3].metric("Enveloppes", f"{data['Enveloppe'].nunique()}")
    k[4].metric("Classes d'actifs", f"{data['Classe'].nunique()}")

    # Diversification : poids des lignes
    w = (data.groupby(["Client", "Enveloppe", "Libelle"])["Valeur_actuelle"].sum() / total)
    w = w.sort_values(ascending=False)
    d = st.columns(3)
    d[0].metric("Ligne la plus lourde", f"{w.iloc[0] * 100:.1f} %")
    d[1].metric("5 plus grosses lignes", f"{w.iloc[:5].sum() * 100:.1f} %")
    d[2].metric("Nb effectif de lignes", f"{1.0 / float((w ** 2).sum()):.1f}",
                help="Inverse de la somme des carres des poids. Plus il est proche du nombre de lignes, "
                     "plus l'encours est reparti de facon egale.")

    order = st.radio("Regrouper par", ["Enveloppe puis classe d'actifs", "Classe d'actifs puis enveloppe"],
                     horizontal=True, key="syn_order")
    levels = ["Enveloppe", "Classe"] if order.startswith("Enveloppe") else ["Classe", "Enveloppe"]
    path = (["Client"] if (multi and scope == "Tous les clients") else []) + levels + ["Libelle"]

    fig = px.sunburst(data, path=path, values="Valeur_actuelle", color=path[0],
                      color_discrete_sequence=palette)
    fig.update_traces(
        insidetextorientation="radial",
        marker=dict(line=dict(color=BLACK, width=1)),
        textfont=dict(family=FONT, size=12),
        hovertemplate=("<b>%{label}</b><br>%{value:,.0f} €<br>%{percentRoot:.1%} du total"
                       "<br>%{percentParent:.1%} du niveau parent<extra></extra>"),
    )
    fig.update_layout(
        title=dict(text="REPARTITION DE L'ENCOURS  (CLIQUE SUR UNE PART POUR ZOOMER)", x=0.0, xanchor="left",
                   font=dict(color=ACCENT, size=13)),
        paper_bgcolor=BLACK, plot_bgcolor=BLACK,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=10, r=10, t=50, b=10), height=640,
        separators=", ",
        hoverlabel=dict(bgcolor="#111418", bordercolor=ACCENT,
                        font=dict(family=FONT, color="#FFFFFF", size=12)),
    )
    st.plotly_chart(fig, use_container_width=True)

    tbl = (data.groupby("Classe", as_index=False)
           .agg(Encours=("Valeur_actuelle", "sum"), PV=("Plus_value", "sum"))
           .sort_values("Encours", ascending=False))
    tbl["Poids"] = (tbl["Encours"] / total * 100).round(1)
    tbl["Encours"] = tbl["Encours"].round(0)
    tbl["PV"] = tbl["PV"].round(0)
    st.dataframe(
        tbl.rename(columns={"Classe": "Classe d'actifs", "Encours": "Encours (€)",
                            "PV": "Plus-value (€)", "Poids": "Poids (%)"}),
        hide_index=True, use_container_width=True,
        column_config={"Encours (€)": st.column_config.NumberColumn(format="%d"),
                       "Plus-value (€)": st.column_config.NumberColumn(format="%d"),
                       "Poids (%)": st.column_config.NumberColumn(format="%.1f")})

    with st.expander("Lignes lues dans le fichier"):
        show = data.drop(columns=["Client"] if not multi else []).copy()
        show["Valeur_achat"] = show["Valeur_achat"].round(0)
        show["Valeur_actuelle"] = show["Valeur_actuelle"].round(0)
        show["Plus_value"] = show["Plus_value"].round(0)
        st.dataframe(show.rename(columns={"Valeur_achat": "Valeur d'achat (€)",
                                          "Valeur_actuelle": "Valeur actuelle (€)",
                                          "Plus_value": "Plus-value (€)"}),
                     hide_index=True, use_container_width=True)
