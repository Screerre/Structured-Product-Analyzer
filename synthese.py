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
        raise ValueError("colonnes « Libellé » et « Valeur actuelle » (ou « Cours actuel ») introuvables")
    xls = pd.ExcelFile(io.BytesIO(data))
    for sheet in xls.sheet_names:
        raw = xls.parse(sheet, header=None, dtype=object)
        if _find_header(raw) is not None:
            return raw
    raise ValueError("colonnes « Libellé » et « Valeur actuelle » (ou « Cours actuel ») introuvables")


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
        warns.append("pas de quantité ni de valeur actuelle : le cours actuel est utilisé comme valeur de la ligne.")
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
        "Libellé": out["libelle"].astype(str).str.strip(),
        "Classe": _text(out, "classe", "Non classé"),
        "Type": _text(out, "type", ""),
        "Valeur_achat": vachat,
        "Valeur_actuelle": va,
    })
    res["Plus_value"] = res["Valeur_actuelle"] - res["Valeur_achat"]

    bad = res["Valeur_actuelle"].isna() | (res["Valeur_actuelle"] <= 0)
    if bad.any():
        warns.append(f"{int(bad.sum())} ligne(s) ignorée(s) : valeur actuelle absente ou nulle.")
    res = res[~bad].reset_index(drop=True)
    if res.empty:
        raise ValueError("aucune ligne exploitable")
    if "classe" not in cols:
        warns.append("colonne « Classe d'actifs » absente : toutes les lignes sont « Non classé ».")
    return res, warns


def _eur(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " €"


def _tree(df: pd.DataFrame, path: list, value: str = "Valeur_actuelle") -> list:
    """Arbre imbrique {name, children | value} suivant les colonnes de `path`."""
    out = []
    for key, g in df.groupby(path[0], sort=False):
        node = {"name": str(key)}
        if len(path) == 1:
            node["value"] = float(g[value].sum())
        else:
            node["children"] = _tree(g, path[1:], value)
        out.append(node)
    return out


SUNBURST_HTML = r"""
<style>
html,body{margin:0;background:#000;overflow:hidden}
#wrap{position:relative;width:100%;height:__H__px;background:#000;
  font-family:'Source Sans Pro','Helvetica Neue',Arial,sans-serif;user-select:none}
svg{width:100%;height:100%;display:block}
.arc{stroke:#000;stroke-width:1.6;cursor:pointer;transition:fill .55s ease,filter .15s}
.arc.leaf{cursor:default}
.arc:hover{filter:brightness(1.2)}
.lbl{fill:#fff;font-weight:600;pointer-events:none;paint-order:stroke;
  stroke:rgba(0,0,0,.5);stroke-width:2.4px;stroke-linejoin:round;animation:fi .45s ease both}
@keyframes fi{from{opacity:0}to{opacity:1}}
#tip{position:absolute;pointer-events:none;background:#111418;border:1px solid #4EA8DE;color:#fff;
  padding:8px 11px;font-size:12.5px;line-height:1.45;border-radius:3px;display:none;white-space:nowrap}
#hole{cursor:default}
.c1{fill:#D7DCE2;font-size:15px;font-weight:600;text-anchor:middle}
.c2{fill:#4EA8DE;font-size:23px;font-weight:700;text-anchor:middle}
.c3{fill:#8794A3;font-size:12px;text-anchor:middle}
#ttl{position:absolute;left:2px;top:0;color:#4EA8DE;font-size:13px;letter-spacing:.6px}
#hint{position:absolute;right:2px;top:1px;color:#5d6773;font-size:11.5px}
</style>
<div id="wrap">
  <div id="ttl">RÉPARTITION DE L'ENCOURS</div>
  <svg id="svg" viewBox="-350 -330 700 660">
    <g id="arcs"></g>
    <circle id="hole" r="86" fill="#000" stroke="#1B1F24" stroke-width="1.5"></circle>
    <g id="lbls"></g>
    <text id="t1" class="c1" y="-14"></text>
    <text id="t2" class="c2" y="16"></text>
    <text id="t3" class="c3" y="38"></text>
  </svg>
  <div id="hint">Clique sur une part pour zoomer, au centre pour remonter</div>
  <div id="tip"></div>
</div>
<script>
const DATA = __DATA__;
const ROOT_LABEL = __LABEL__;
const PALETTE = ["#4EA8DE","#3FB68B","#8A7FD6","#D9798B","#4FB3BF","#B084CC","#7FA7C9","#6FB38A","#A3B3C4","#C48BA8"];
const R = 322, HOLE = 90, TAU = Math.PI * 2, NS = "http://www.w3.org/2000/svg";
const nf = new Intl.NumberFormat('fr-FR', {maximumFractionDigits: 0});
const eur = v => nf.format(Math.round(v)).replace(/[  ]/g, ' ') + ' €';
const pct = v => (v * 100).toFixed(1).replace('.', ',') + ' %';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function build(n, parent, depth) {
  const node = {name: n.name, parent, depth, children: [], value: 0};
  if (n.children && n.children.length) {
    node.children = n.children.map(c => build(c, node, depth + 1));
    node.children.sort((a, b) => b.value - a.value);
    node.value = node.children.reduce((s, c) => s + c.value, 0);
  } else { node.value = n.value; }
  node.h = node.children.length ? 1 + Math.max(...node.children.map(c => c.h)) : 0;
  return node;
}
const root = build({name: ROOT_LABEL, children: DATA}, null, 0);
(function part(n, x0) {
  n.x0 = x0; let x = x0;
  for (const c of n.children) { part(c, x); x += c.value / root.value; }
  n.x1 = x0 + n.value / root.value;
})(root, 0);
const all = [];
(function walk(n) { all.push(n); n.children.forEach(walk); })(root);

function mix(hex, t) {
  const h = hex.replace('#', ''), v = [0, 2, 4].map(i => parseInt(h.substr(i, 2), 16));
  return '#' + v.map(c => Math.round(c + (255 - c) * t).toString(16).padStart(2, '0')).join('');
}
// couleur d'un noeud selon la vue courante : les enfants directs de la vue ont chacun leur teinte,
// les niveaux plus profonds reprennent la teinte du parent en plus clair
function colorOf(n, f) {
  let c1 = n; while (c1.depth > f.depth + 1) c1 = c1.parent;
  const base = PALETTE[f.children.indexOf(c1) % PALETTE.length];
  const d = n.depth - f.depth;
  if (d <= 1) return base;
  const j = n.parent.children.indexOf(n);
  return mix(base, 0.16 + 0.11 * (j % 3));
}
function arcPath(a0, a1, r0, r1) {
  if (a1 - a0 < 1e-4 || r1 - r0 < 0.5) return '';
  if (a1 - a0 > TAU - 1e-4) a1 = a0 + TAU - 1e-4;
  const P = (a, r) => [r * Math.sin(a), -r * Math.cos(a)];
  const lg = (a1 - a0) > Math.PI ? 1 : 0;
  const A = P(a0, r1), B = P(a1, r1), C = P(a1, r0), D = P(a0, r0);
  return `M${A[0]},${A[1]}A${r1},${r1} 0 ${lg} 1 ${B[0]},${B[1]}L${C[0]},${C[1]}A${r0},${r0} 0 ${lg} 0 ${D[0]},${D[1]}Z`;
}
function target(n, f, rings) {
  const span = f.x1 - f.x0, cl = v => Math.max(0, Math.min(1, v));
  const a0 = cl((n.x0 - f.x0) / span) * TAU, a1 = cl((n.x1 - f.x0) / span) * TAU;
  const d = n.depth - f.depth, rad = j => HOLE + (R - HOLE) * Math.max(0, Math.min(rings, j)) / rings;
  const vis = d >= 1 && d <= rings && n.x0 >= f.x0 - 1e-9 && n.x1 <= f.x1 + 1e-9;
  return {a0, a1, r0: rad(d - 1), r1: rad(d), op: vis ? 1 : 0, vis};
}

const gArcs = document.getElementById('arcs'), gLbl = document.getElementById('lbls');
const tip = document.getElementById('tip'), wrap = document.getElementById('wrap');
all.forEach(n => {
  n.cur = {a0: 0, a1: 0, r0: HOLE, r1: HOLE, op: 0};
  const p = document.createElementNS(NS, 'path');
  p.setAttribute('class', 'arc' + (n.children.length ? '' : ' leaf'));
  p.style.opacity = 0; p.style.pointerEvents = 'none';
  n.el = p; gArcs.appendChild(p);
  p.addEventListener('click', () => { if (n.children.length) go(n, 650); });
  p.addEventListener('mousemove', e => showTip(n, e));
  p.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
});
function showTip(n, e) {
  let h = `<b>${esc(n.name)}</b><br>${eur(n.value)}<br>${pct(n.value / root.value)} du total`;
  if (n.parent && n.parent !== root) h += `<br>${pct(n.value / n.parent.value)} de ${esc(n.parent.name)}`;
  tip.innerHTML = h; tip.style.display = 'block';
  const b = wrap.getBoundingClientRect();
  let x = e.clientX - b.left + 16, y = e.clientY - b.top + 14;
  if (x + tip.offsetWidth > b.width - 4) x = e.clientX - b.left - tip.offsetWidth - 16;
  if (y + tip.offsetHeight > b.height - 4) y = e.clientY - b.top - tip.offsetHeight - 14;
  tip.style.left = Math.max(2, x) + 'px'; tip.style.top = Math.max(2, y) + 'px';
}

let focus = root, rings = 2, anim = null;
function setCenter() {
  const t1 = document.getElementById('t1'), t2 = document.getElementById('t2'), t3 = document.getElementById('t3');
  const nm = focus === root ? 'Encours total' : focus.name;
  t1.textContent = nm.length > 22 ? nm.slice(0, 21) + '…' : nm;
  t2.textContent = eur(focus.value);
  t3.textContent = focus === root ? '' : pct(focus.value / root.value) + ' du total';
  const hole = document.getElementById('hole');
  hole.style.cursor = focus === root ? 'default' : 'pointer';
}
document.getElementById('hole').addEventListener('click', () => { if (focus.parent) go(focus.parent, 650); });
['t1','t2','t3'].forEach(id => document.getElementById(id).style.pointerEvents = 'none');

function labels() {
  gLbl.innerHTML = '';
  let k = 0;
  all.forEach(n => {
    if (!n.t.vis) return;
    const c = n.cur, am = (c.a0 + c.a1) / 2, rm = (c.r0 + c.r1) / 2;
    const arcLen = rm * (c.a1 - c.a0), thick = c.r1 - c.r0, d = n.depth - focus.depth;
    const fs = Math.max(11, Math.min(14.5, thick * 0.3));
    if (thick < fs + 8) return;
    const cw = fs * 0.6, maxCh = Math.floor((arcLen - 10) / cw), minTrunc = d === 1 ? 7 : 14;
    const share = pct(n.value / focus.value);
    let txt = n.name + '  ' + share;
    if (txt.length > maxCh) txt = n.name;
    if (txt.length > maxCh) { if (maxCh < minTrunc || (d > 1 && n.children.length)) return; txt = n.name.slice(0, maxCh - 1) + '…'; }
    const flip = Math.cos(am) < 0, id = 'pp' + (k++);
    const P = (a, r) => [r * Math.sin(a), -r * Math.cos(a)];
    const lg = (c.a1 - c.a0) > Math.PI ? 1 : 0;
    const A = P(c.a0, rm), B = P(c.a1, rm);
    const path = document.createElementNS(NS, 'path');
    path.setAttribute('id', id);
    path.setAttribute('d', flip ? `M${B[0]},${B[1]}A${rm},${rm} 0 ${lg} 0 ${A[0]},${A[1]}`
                                : `M${A[0]},${A[1]}A${rm},${rm} 0 ${lg} 1 ${B[0]},${B[1]}`);
    path.setAttribute('fill', 'none');
    const t = document.createElementNS(NS, 'text');
    t.setAttribute('class', 'lbl'); t.setAttribute('font-size', fs);
    t.setAttribute('text-anchor', 'middle'); t.setAttribute('dy', '.35em');
    const tp = document.createElementNS(NS, 'textPath');
    tp.setAttribute('href', '#' + id);
    tp.setAttributeNS('http://www.w3.org/1999/xlink', 'xlink:href', '#' + id);
    tp.setAttribute('startOffset', '50%');
    tp.textContent = txt;
    t.appendChild(tp); gLbl.appendChild(path); gLbl.appendChild(t);
  });
}

function go(f, dur) {
  focus = f; rings = Math.max(1, Math.min(2, f.h));
  gLbl.innerHTML = ''; tip.style.display = 'none'; setCenter();
  all.forEach(n => {
    n.t = target(n, f, rings); n.s = Object.assign({}, n.cur);
    if (n.t.vis) n.el.style.fill = colorOf(n, f);
    n.el.style.pointerEvents = n.t.vis ? 'auto' : 'none';
  });
  const t0 = performance.now();
  cancelAnimationFrame(anim);
  function step(now) {
    const k = dur ? Math.min(1, (now - t0) / dur) : 1;
    const e = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    all.forEach(n => {
      const s = n.s, t = n.t, L = (a, b) => a + (b - a) * e;
      const c = n.cur = {a0: L(s.a0, t.a0), a1: L(s.a1, t.a1), r0: L(s.r0, t.r0), r1: L(s.r1, t.r1), op: L(s.op, t.op)};
      n.el.setAttribute('d', arcPath(c.a0, c.a1, c.r0, c.r1));
      n.el.style.opacity = c.op;
    });
    if (k < 1) anim = requestAnimationFrame(step); else labels();
  }
  anim = requestAnimationFrame(step);
}
go(root, 900);
</script>
"""


def build_sunburst_html(data: pd.DataFrame, path: list, root_label: str, height: int = 700) -> str:
    """Page HTML autonome (SVG + JS, sans dependance externe) du Sunburst."""
    import json
    payload = json.dumps(_tree(data, path), ensure_ascii=False).replace("</", "<\\/")
    label = json.dumps(root_label, ensure_ascii=False).replace("</", "<\\/")
    return (SUNBURST_HTML.replace("__H__", str(height))
            .replace("__DATA__", payload).replace("__LABEL__", label))


def synthese_tab():
    import streamlit as st
    import streamlit.components.v1 as components

    st.markdown("Vue globale des **encours** d'un client, à partir de l'export de son portefeuille.")
    files = st.file_uploader("Export du portefeuille (Excel ou CSV), un fichier par client",
                             type=["xlsx", "csv"], accept_multiple_files=True, key="syn_files")
    st.caption("Le fichier est lu dans l'application : aucune donnée n'est envoyée à un service externe.")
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
    w = (data.groupby(["Client", "Enveloppe", "Libellé"])["Valeur_actuelle"].sum() / total)
    w = w.sort_values(ascending=False)
    d = st.columns(3)
    d[0].metric("Ligne la plus lourde", f"{w.iloc[0] * 100:.1f} %")
    d[1].metric("5 plus grosses lignes", f"{w.iloc[:5].sum() * 100:.1f} %")
    d[2].metric("Nb effectif de lignes", f"{1.0 / float((w ** 2).sum()):.1f}",
                help="Inverse de la somme des carrés des poids. Plus il est proche du nombre de lignes, "
                     "plus l'encours est réparti de façon égale.")

    # ----- Rapport PDF du client -----
    with st.expander("Rapport PDF du portefeuille"):
        if multi and scope == "Tous les clients":
            st.info("Sélectionne un client dans la liste ci-dessus pour générer son rapport.")
        else:
            try:
                from pdf_report import generate_portfolio_pdf, DEFAULT_BRAND
                cname = str(data["Client"].iloc[0])
                c1, c2 = st.columns(2)
                cab = c1.text_input("Nom du cabinet", key="pdf_cab")
                ori = c2.text_input("N° ORIAS", key="pdf_orias")
                c3, c4 = st.columns(2)
                cli = c3.text_input("Nom du client (affiché sur le rapport)", value=cname,
                                    key=f"pdf_client_{cname}")
                if "pdf_color" not in st.session_state:
                    st.session_state["pdf_color"] = DEFAULT_BRAND
                col = c4.color_picker("Couleur du cabinet", key="pdf_color")
                logo = st.file_uploader("Logo du cabinet (PNG ou JPG, facultatif)",
                                        type=["png", "jpg", "jpeg"], key="pdf_logo")
                st.caption("Ces informations ne sont pas conservées : elles sont à ressaisir à chaque session.")
                pdf_bytes = generate_portfolio_pdf(data, {
                    "cabinet": cab, "orias": ori, "client": cli, "couleur": col,
                    "logo": logo.getvalue() if logo is not None else None})
                fname = "bilan_" + "".join(ch if ch.isalnum() else "_" for ch in cli).strip("_") + ".pdf"
                kw = dict(label="Télécharger le rapport PDF", data=pdf_bytes, file_name=fname,
                          mime="application/pdf", type="primary", key="dl_pdf_pf")
                try:
                    st.download_button(on_click="ignore", **kw)
                except TypeError:
                    st.download_button(**kw)
            except Exception as e:
                st.warning(f"Le rapport PDF n'a pas pu être généré : {type(e).__name__} : {e}")

    order = st.radio("Regrouper par", ["Enveloppe puis classe d'actifs", "Classe d'actifs puis enveloppe"],
                     horizontal=True, key="syn_order")
    levels = ["Enveloppe", "Classe"] if order.startswith("Enveloppe") else ["Classe", "Enveloppe"]
    path = (["Client"] if (multi and scope == "Tous les clients") else []) + levels + ["Libellé"]

    components.html(build_sunburst_html(data, path, "Portefeuille", height=700), height=710)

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
