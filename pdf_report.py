"""
Rapport PDF de portefeuille d'un client (A4), pour le CGP.

Pure Python (ReportLab) : aucune dependance systeme, graphiques vectoriels nets
a l'impression, couleur du cabinet parametrable, pied de page sur chaque page.

Entree : le DataFrame du portefeuille d'UN client (colonnes Client, Enveloppe, ISIN,
Libellé, Classe, Type, Valeur_achat, Valeur_actuelle, Plus_value, tel que retourne par
`synthese.parse_portfolio`) et un dict `brand` (cabinet, ORIAS, couleur, logo, client).
"""
import io
import re
from datetime import date
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.graphics.shapes import Drawing, Rect, String, Wedge, Circle
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle, KeepTogether, Image, HRFlowable)

NB = " "  # espace insecable
DEFAULT_BRAND = "#1E3A8A"

INK = colors.HexColor("#0F172A")
TEXT = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#64748B")
LINE = colors.HexColor("#E2E8F0")
PANEL = colors.HexColor("#F8FAFC")
PANEL2 = colors.HexColor("#F1F5F9")
GREEN = colors.HexColor("#2F9E77")
RED = colors.HexColor("#C8453D")
SLATE = colors.HexColor("#94A3B8")

PAGE_W, PAGE_H = A4
M_L = M_R = 18 * mm
M_T = 16 * mm
M_B = 22 * mm
CONTENT_W = PAGE_W - M_L - M_R


# ------------------------------------------------------------------
# Formats
# ------------------------------------------------------------------
def _eur(x, sign=False):
    v = float(x)
    s = f"{abs(v):,.0f}".replace(",", NB)
    pre = ("+" if v > 0 else "-" if v < 0 else "") if sign else ("-" if v < 0 else "")
    return f"{pre}{s}{NB}€"


def _eur_short(x):
    v = float(x)
    if abs(v) >= 1e6:
        return f"{v / 1e6:.2f}".replace(".", ",") + f"{NB}M€"
    if abs(v) >= 1e3:
        return f"{v / 1e3:.0f}{NB}k€"
    return f"{v:.0f}{NB}€"


def _pct(x, nd=1, sign=False):
    """x en fraction -> '12,3 %'."""
    v = float(x) * 100.0
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace(".", ",") + NB + "%"


def _safe_color(hexcode):
    if isinstance(hexcode, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", hexcode.strip()):
        return colors.HexColor(hexcode.strip())
    return colors.HexColor(DEFAULT_BRAND)


def _mix(c, w, base=colors.white):
    return colors.Color(c.red * w + base.red * (1 - w), c.green * w + base.green * (1 - w),
                        c.blue * w + base.blue * (1 - w))


def _esc(s):
    return escape(str(s))


def _palette(brand_col, n):
    base = [brand_col, GREEN, _mix(brand_col, 0.60), MUTED, _mix(brand_col, 0.35),
            colors.HexColor("#7C9CBF"), SLATE, colors.HexColor("#CBD5E1")]
    return [base[i % len(base)] for i in range(n)]


# ------------------------------------------------------------------
# Graphiques
# ------------------------------------------------------------------
def chart_donut(labels, values, cols, center_top, center_bottom, size=150):
    d = Drawing(size, size)
    cx = cy = size / 2
    R, r = size / 2 - 2, size / 2 - 30
    tot = float(sum(values))
    if len(values) == 1 or max(values) / tot > 0.9999:
        d.add(Circle(cx, cy, R, fillColor=cols[0], strokeColor=colors.white, strokeWidth=1.5))
    else:
        ang = 90.0
        for v, c in zip(values, cols):
            sweep = 360.0 * v / tot
            d.add(Wedge(cx, cy, R, ang - sweep, ang, radius1=r, fillColor=c,
                        strokeColor=colors.white, strokeWidth=1.5))
            ang -= sweep
    d.add(Circle(cx, cy, r, fillColor=colors.white, strokeColor=None))
    d.add(String(cx, cy + 1, center_top, fontName="Helvetica-Bold", fontSize=13, fillColor=INK,
                 textAnchor="middle"))
    d.add(String(cx, cy - 11, center_bottom, fontName="Helvetica", fontSize=7, fillColor=MUTED,
                 textAnchor="middle"))
    return d


def _dot(col):
    d = Drawing(9, 9)
    d.add(Rect(0, 1, 8, 8, fillColor=col, strokeColor=None))
    return d


def _bar(frac, col, width=40 * mm, height=7):
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=PANEL2, strokeColor=None))
    w = max(min(frac, 1.0), 0.0) * width
    if w > 0:
        d.add(Rect(0, 0, w, height, fillColor=col, strokeColor=None))
    return d


# ------------------------------------------------------------------
# Pied de page avec "Page i / n"
# ------------------------------------------------------------------
def _make_canvas(footer_left, footer_date, brand_col):
    class NumberedCanvas(canvas.Canvas):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._saved)
            for state in self._saved:
                self.__dict__.update(state)
                self._footer(n)
                super().showPage()
            super().save()

        def _footer(self, n):
            self.saveState()
            self.setStrokeColor(LINE)
            self.setLineWidth(0.6)
            self.line(M_L, 15 * mm, PAGE_W - M_R, 15 * mm)
            self.setFont("Helvetica", 7)
            self.setFillColor(MUTED)
            self.drawString(M_L, 11 * mm, footer_left)
            self.drawString(M_L, 7.5 * mm, footer_date)
            self.drawRightString(PAGE_W - M_R, 11 * mm, f"Page {self._pageNumber} / {n}")
            self.setFillColor(brand_col)
            self.rect(0, PAGE_H - 3, PAGE_W, 3, stroke=0, fill=1)
            self.restoreState()

    return NumberedCanvas


# ------------------------------------------------------------------
# Styles et petits blocs
# ------------------------------------------------------------------
def _styles(brand_col):
    return {
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=22, leading=26,
                                textColor=brand_col, alignment=TA_LEFT),
        "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=8, leading=10,
                            textColor=brand_col, spaceBefore=14, spaceAfter=6),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=14, textColor=TEXT),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=7.5, leading=10.5,
                                textColor=MUTED),
        "kpi_l": ParagraphStyle("kpi_l", fontName="Helvetica", fontSize=7, leading=9, textColor=MUTED),
        "kpi_v": ParagraphStyle("kpi_v", fontName="Helvetica-Bold", fontSize=16, leading=20,
                                textColor=INK),
        "kpi_s": ParagraphStyle("kpi_s", fontName="Helvetica", fontSize=7, leading=9, textColor=MUTED),
        "k": ParagraphStyle("k", fontName="Helvetica", fontSize=8.5, leading=11, textColor=MUTED),
        "v": ParagraphStyle("v", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=INK),
        "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=MUTED),
        "thr": ParagraphStyle("thr", fontName="Helvetica-Bold", fontSize=7.5, leading=10,
                              textColor=MUTED, alignment=TA_RIGHT),
        "td": ParagraphStyle("td", fontName="Helvetica", fontSize=8.5, leading=11, textColor=TEXT),
        "tdr": ParagraphStyle("tdr", fontName="Helvetica", fontSize=8.5, leading=11, textColor=TEXT,
                              alignment=TA_RIGHT),
        "tdb": ParagraphStyle("tdb", fontName="Helvetica-Bold", fontSize=8.5, leading=11,
                              textColor=INK),
        "tdrb": ParagraphStyle("tdrb", fontName="Helvetica-Bold", fontSize=8.5, leading=11,
                               textColor=INK, alignment=TA_RIGHT),
    }


def _section(text, st):
    return Paragraph(_esc(text).upper(), st["h"])


def _no_pad(extra=None):
    cmds = [("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("VALIGN", (0, 0), (-1, -1), "TOP")]
    return TableStyle(cmds + (extra or []))


def _kpi_cards(cards, st, brand_col):
    gap = 6
    n = len(cards)
    w = (CONTENT_W - (n - 1) * gap) / n
    row, widths = [], []
    for i, (label, val, sub) in enumerate(cards):
        t = Table([[Paragraph(label, st["kpi_l"])], [Paragraph(val, st["kpi_v"])],
                   [Paragraph(_esc(sub), st["kpi_s"])]], colWidths=[w])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PANEL), ("LINEABOVE", (0, 0), (-1, 0), 2.2, brand_col),
            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
            ("TOPPADDING", (0, 1), (-1, 1), 1), ("BOTTOMPADDING", (0, 1), (-1, 1), 1),
            ("TOPPADDING", (0, 2), (-1, 2), 0), ("BOTTOMPADDING", (0, 2), (-1, 2), 8)]))
        row.append(t)
        widths.append(w)
        if i < n - 1:
            row.append("")
            widths.append(gap)
    outer = Table([row], colWidths=widths)
    outer.setStyle(_no_pad())
    return outer


def _kv_table(pairs, st):
    half = (len(pairs) + 1) // 2
    left, right = pairs[:half], pairs[half:]
    right = right + [("", "")] * (len(left) - len(right))
    rows = []
    for (k1, v1), (k2, v2) in zip(left, right):
        rows.append([Paragraph(_esc(k1), st["k"]), Paragraph(_esc(v1), st["v"]), "",
                     Paragraph(_esc(k2), st["k"]), Paragraph(_esc(v2), st["v"])])
    cw = [CONTENT_W * 0.23, CONTENT_W * 0.25, CONTENT_W * 0.04, CONTENT_W * 0.23, CONTENT_W * 0.25]
    t = Table(rows, colWidths=cw)
    cmds = [("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for i in range(len(rows)):
        cmds.append(("LINEBELOW", (0, i), (1, i), 0.4, LINE))
        if right[i][0]:
            cmds.append(("LINEBELOW", (3, i), (4, i), 0.4, LINE))
    t.setStyle(TableStyle(cmds))
    return t


def _grid(head, body, widths, brand_col, total_row=None):
    rows = [head] + body + ([total_row] if total_row else [])
    t = Table(rows, colWidths=widths, repeatRows=1)
    cmds = [("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 0), (-1, 0), PANEL2), ("LINEBELOW", (0, 0), (-1, 0), 0.8, brand_col)]
    last = len(body)
    for i in range(1, last + 1):
        cmds.append(("LINEBELOW", (0, i), (-1, i), 0.3, LINE))
    if total_row:
        cmds += [("LINEABOVE", (0, last + 1), (-1, last + 1), 0.8, brand_col),
                 ("BACKGROUND", (0, last + 1), (-1, last + 1), PANEL)]
    t.setStyle(TableStyle(cmds))
    return t


def _logo_flowable(logo_bytes, max_h=13 * mm, max_w=45 * mm):
    if not logo_bytes:
        return None
    try:
        iw, ih = ImageReader(io.BytesIO(logo_bytes)).getSize()
        k = min(max_h / ih, max_w / iw)
        return Image(io.BytesIO(logo_bytes), width=iw * k, height=ih * k)
    except Exception:
        return None


def _shorten(s, n=70):
    s = str(s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ------------------------------------------------------------------
# Calculs
# ------------------------------------------------------------------
def _stats(df):
    total = float(df["Valeur_actuelle"].sum())
    m = df["Valeur_achat"].notna()
    achat = float(df.loc[m, "Valeur_achat"].sum())
    pv = float(df.loc[m, "Valeur_actuelle"].sum()) - achat if m.any() else None
    pv_pct = (pv / achat) if (pv is not None and achat > 0) else None

    lines = (df.groupby(["Enveloppe", "Libellé", "Classe"], as_index=False)
             .agg(Valeur=("Valeur_actuelle", "sum")).sort_values("Valeur", ascending=False))
    lines["Poids"] = lines["Valeur"] / total
    w = lines["Poids"].to_numpy()
    n_eff = 1.0 / float((w ** 2).sum())

    cls = (df.groupby("Classe", as_index=False)
           .agg(Valeur=("Valeur_actuelle", "sum"), PV=("Plus_value", "sum"),
                nPV=("Plus_value", "count"))
           .sort_values("Valeur", ascending=False))
    cls["Poids"] = cls["Valeur"] / total

    env = (df.groupby("Enveloppe", as_index=False)
           .agg(Valeur=("Valeur_actuelle", "sum"), PV=("Plus_value", "sum"),
                nPV=("Plus_value", "count"), Lignes=("Libellé", "count"))
           .sort_values("Valeur", ascending=False))
    env["Poids"] = env["Valeur"] / total
    return dict(total=total, pv=pv, pv_pct=pv_pct, lines=lines, n_eff=n_eff, cls=cls, env=env,
                n_lines=len(lines), top1=float(w[0]), top5=float(w[:5].sum()))


def build_summary(stt, client):
    cls, env, lines = stt["cls"], stt["env"], stt["lines"]
    nm = f"Le portefeuille de <b>{_esc(client)}</b>" if client else "Le portefeuille"
    parts = [f"{nm} totalise <b>{_eur(stt['total'])}</b> répartis sur {stt['n_lines']} lignes "
             f"et {len(env)} enveloppe{'s' if len(env) > 1 else ''}."]
    parts.append(f"La classe d'actifs dominante est <b>{_esc(cls.iloc[0]['Classe'])}</b> "
                 f"({_pct(cls.iloc[0]['Poids'])} de l'encours) et l'enveloppe la plus importante est "
                 f"<b>{_esc(env.iloc[0]['Enveloppe'])}</b> ({_pct(env.iloc[0]['Poids'])}).")
    parts.append(f"La ligne la plus lourde pèse {_pct(stt['top1'])} et les cinq plus grosses lignes "
                 f"{_pct(stt['top5'])} de l'encours ; le nombre effectif de lignes est de "
                 f"{stt['n_eff']:.1f}".replace(".", ",") + ".")
    if stt["pv"] is not None:
        tail = f" ({_pct(stt['pv_pct'], 1, sign=True)})" if stt["pv_pct"] is not None else ""
        parts.append(f"La plus-value latente sur les lignes dont le prix d'achat est connu s'élève à "
                     f"<b>{_eur(stt['pv'], sign=True)}</b>{tail}.")
    return " ".join(parts)


# ------------------------------------------------------------------
# Document
# ------------------------------------------------------------------
def generate_portfolio_pdf(df: pd.DataFrame, brand: dict) -> bytes:
    """PDF (bytes) du portefeuille d'un client. `df` ne doit contenir que ce client."""
    if df is None or len(df) == 0:
        raise ValueError("portefeuille vide")
    brand_col = _safe_color(brand.get("couleur", DEFAULT_BRAND))
    st = _styles(brand_col)
    cabinet = (brand.get("cabinet") or "").strip()
    orias = (brand.get("orias") or "").strip()
    client = (brand.get("client") or "").strip()
    today = date.today()

    left = cabinet if cabinet else "Autocall Analyzer"
    if orias:
        left += f"  ·  ORIAS n°{NB}{orias}"
    left += "  ·  Document d'aide à la décision"
    foot_date = f"Édité le {today.strftime('%d/%m/%Y')}"

    stt = _stats(df)
    total = stt["total"]

    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=M_L, rightMargin=M_R, topMargin=M_T,
                          bottomMargin=M_B, title=f"Bilan de portefeuille - {client}".strip(" -"),
                          author=cabinet or "Autocall Analyzer")
    doc.addPageTemplates([PageTemplate(id="p", frames=[
        Frame(M_L, M_B, CONTENT_W, PAGE_H - M_T - M_B, leftPadding=0, rightPadding=0,
              topPadding=0, bottomPadding=0)])])

    story = []

    # ----- En-tete -----
    left_block = [Paragraph("Bilan de portefeuille", st["title"]), Spacer(1, 3)]
    if client:
        left_block.append(Paragraph(f"Client : <b>{_esc(client)}</b>", st["sub"]))
    left_block.append(Paragraph(f"Situation à la date d'édition : {today.strftime('%d/%m/%Y')}", st["sub"]))
    logo = _logo_flowable(brand.get("logo"))
    head = Table([[left_block, logo if logo else ""]], colWidths=[CONTENT_W - 50 * mm, 50 * mm])
    head.setStyle(_no_pad([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT")]))
    story += [head, Spacer(1, 8), HRFlowable(width="100%", thickness=1.2, color=brand_col),
              Spacer(1, 14)]

    # ----- KPI -----
    if stt["pv"] is not None:
        pv_val = _eur(stt["pv"], sign=True)
        pv_sub = _pct(stt["pv_pct"], 1, sign=True) if stt["pv_pct"] is not None else "sur prix d'achat connu"
    else:
        pv_val, pv_sub = "n.d.", "prix d'achat non fournis"
    story.append(_kpi_cards([
        ("ENCOURS TOTAL", _eur(total), f"{len(stt['env'])} enveloppe{'s' if len(stt['env']) > 1 else ''}"),
        ("PLUS-VALUE LATENTE", pv_val, pv_sub),
        ("NOMBRE DE LIGNES", f"{stt['n_lines']}", f"{len(stt['cls'])} classes d'actifs"),
        ("LIGNE LA PLUS LOURDE", _pct(stt["top1"]), f"5 premières : {_pct(stt['top5'])}"),
    ], st, brand_col))
    story.append(Spacer(1, 14))

    # ----- Lecture -----
    box = Table([[Paragraph("<b>Lecture du portefeuille</b><br/>" + build_summary(stt, client), st["body"])]],
                colWidths=[CONTENT_W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL2),
                             ("LINEBEFORE", (0, 0), (0, 0), 3, brand_col),
                             ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                             ("TOPPADDING", (0, 0), (-1, -1), 11), ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))
    story.append(box)

    # ----- Classes d'actifs : anneau + tableau -----
    cls = stt["cls"]
    MAXC = 7
    if len(cls) > MAXC:
        top, rest = cls.iloc[:MAXC - 1], cls.iloc[MAXC - 1:]
        autres = pd.DataFrame([{"Classe": "Autres classes", "Valeur": rest["Valeur"].sum(),
                                "PV": rest["PV"].sum(), "nPV": rest["nPV"].sum(),
                                "Poids": rest["Poids"].sum()}])
        cls_show = pd.concat([top, autres], ignore_index=True)
    else:
        cls_show = cls.reset_index(drop=True)
    cols = _palette(brand_col, len(cls_show))
    donut = chart_donut(list(cls_show["Classe"]), list(cls_show["Valeur"]), cols,
                        _eur_short(total), "encours total")
    rows = [[Paragraph("", st["th"]), Paragraph("CLASSE D'ACTIFS", st["th"]),
             Paragraph("ENCOURS", st["thr"]), Paragraph("POIDS", st["thr"])]]
    for c, (_, r) in zip(cols, cls_show.iterrows()):
        rows.append([_dot(c), Paragraph(_esc(r["Classe"]), st["td"]),
                     Paragraph(_eur(r["Valeur"]), st["tdr"]), Paragraph(_pct(r["Poids"]), st["tdrb"])])
    leg = Table(rows, colWidths=[8 * mm, 42 * mm, 28 * mm, 18 * mm])
    cmds = [("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), PANEL2),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, brand_col)]
    for i in range(1, len(rows)):
        cmds.append(("LINEBELOW", (0, i), (-1, i), 0.3, LINE))
    leg.setStyle(TableStyle(cmds))
    side = Table([[donut, leg]], colWidths=[CONTENT_W - 96 * mm, 96 * mm])
    side.setStyle(_no_pad([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER")]))
    story.append(KeepTogether([_section("Répartition par classe d'actifs", st), side]))

    # ----- Enveloppes -----
    env = stt["env"]
    head_e = [Paragraph("ENVELOPPE", st["th"]), Paragraph("ENCOURS", st["thr"]),
              Paragraph("POIDS", st["thr"]), Paragraph("", st["th"]),
              Paragraph("PLUS-VALUE", st["thr"])]
    body_e = []
    for _, r in env.iterrows():
        pv = _eur(r["PV"], sign=True) if r["nPV"] > 0 else "n.d."
        body_e.append([Paragraph(_esc(r["Enveloppe"]), st["tdb"]), Paragraph(_eur(r["Valeur"]), st["tdr"]),
                       Paragraph(_pct(r["Poids"]), st["tdr"]), _bar(r["Poids"], brand_col, 38 * mm),
                       Paragraph(pv, st["tdr"])])
    tot_e = [Paragraph("Total", st["tdb"]), Paragraph(_eur(total), st["tdrb"]),
             Paragraph(_pct(1.0, 0), st["tdrb"]), "",
             Paragraph(_eur(stt["pv"], sign=True) if stt["pv"] is not None else "n.d.", st["tdrb"])]
    story.append(KeepTogether([
        _section("Répartition par enveloppe", st),
        _grid(head_e, body_e, [52 * mm, 30 * mm, 18 * mm, 44 * mm, 30 * mm], brand_col, tot_e)]))

    # ----- Principales lignes -----
    lines = stt["lines"].iloc[:12]
    head_l = [Paragraph("LIGNE", st["th"]), Paragraph("ENVELOPPE", st["th"]),
              Paragraph("CLASSE", st["th"]), Paragraph("VALEUR", st["thr"]), Paragraph("POIDS", st["thr"])]
    body_l = [[Paragraph(_esc(_shorten(r["Libellé"], 60)), st["td"]), Paragraph(_esc(r["Enveloppe"]), st["td"]),
               Paragraph(_esc(_shorten(r["Classe"], 28)), st["td"]), Paragraph(_eur(r["Valeur"]), st["tdr"]),
               Paragraph(_pct(r["Poids"]), st["tdrb"])] for _, r in lines.iterrows()]
    story.append(KeepTogether([
        _section(f"Principales lignes ({len(lines)} sur {stt['n_lines']})", st),
        _grid(head_l, body_l, [62 * mm, 28 * mm, 30 * mm, 30 * mm, 24 * mm], brand_col)]))

    # ----- Concentration -----
    pairs = [("Ligne la plus lourde", f"{_shorten(stt['lines'].iloc[0]['Libellé'], 34)} ({_pct(stt['top1'])})"),
             ("5 plus grosses lignes", _pct(stt["top5"])),
             ("Nombre effectif de lignes", f"{stt['n_eff']:.1f}".replace(".", ",")),
             ("Classe dominante", f"{_shorten(cls.iloc[0]['Classe'], 30)} ({_pct(cls.iloc[0]['Poids'])})"),
             ("Enveloppe dominante", f"{env.iloc[0]['Enveloppe']} ({_pct(env.iloc[0]['Poids'])})"),
             ("Nombre de classes d'actifs", f"{len(cls)}")]
    story.append(KeepTogether([_section("Concentration", st), _kv_table(pairs, st),
                               Paragraph("Le nombre effectif de lignes est l'inverse de la somme des carrés des "
                                         "poids : plus il est proche du nombre de lignes, plus l'encours est "
                                         "réparti de façon égale.", st["small"])]))

    # ----- Notes et avertissement -----
    notes = ("<b>Source des données.</b> Ce bilan est établi à partir de l'export de portefeuille fourni par "
             "le cabinet. Les valeurs, les classes d'actifs et les enveloppes sont reprises telles qu'elles "
             "figurent dans ce fichier ; les lignes sans valeur exploitable ont été écartées. La plus-value "
             "latente n'est calculée que sur les lignes dont le prix d'achat est renseigné.")
    disc = ("<b>Avertissement.</b> Ce document est un support d'aide à la décision. Il ne constitue ni un "
            "conseil en investissement personnalisé, ni une offre, ni une promesse de rendement. Les "
            "performances passées ne préjugent pas des performances futures. Seuls les relevés officiels des "
            "établissements teneurs de compte et des assureurs font foi.")
    story.append(Spacer(1, 12))
    story.append(KeepTogether([Paragraph(notes, st["small"]), Spacer(1, 6), Paragraph(disc, st["small"])]))

    doc.build(story, canvasmaker=_make_canvas(left, foot_date, brand_col))
    return buf.getvalue()
