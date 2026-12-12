"""
Rapport PDF d'un produit structure (2 pages A4), pour le CGP et son client.

Pure Python (ReportLab) : aucune dependance systeme, graphiques vectoriels nets
a l'impression, couleur du cabinet parametrable, pied de page sur chaque page.

Entree : un dict `data` (resultats de la simulation) et un dict `brand`
(cabinet, ORIAS, couleur, logo). Voir `generate_pdf`.
"""
import io
import re
from datetime import date
from xml.sax.saxutils import escape

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.graphics.shapes import Drawing, Line, PolyLine, Polygon, Rect, String, Circle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from reportlab.platypus import (HRFlowable, BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle, KeepTogether, Image)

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
def _fr(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def _pct(x, nd=1, sign=False):
    """x en fraction -> '12,3 %'."""
    v = x * 100.0
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace(".", ",") + NB + "%"


def _safe_color(hexcode):
    if isinstance(hexcode, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", hexcode.strip()):
        return colors.HexColor(hexcode.strip())
    return colors.HexColor(DEFAULT_BRAND)


def _mix(c, w, base=colors.white):
    """Melange de la couleur c avec `base` (w = poids de c)."""
    return colors.Color(c.red * w + base.red * (1 - w),
                        c.green * w + base.green * (1 - w),
                        c.blue * w + base.blue * (1 - w))


def _esc(s):
    return escape(str(s))


# ------------------------------------------------------------------
# Graphiques vectoriels
# ------------------------------------------------------------------
def _nice_step(span, target=5):
    raw = span / max(target, 1)
    for s in (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if s >= raw:
            return s
    return raw


class _Axes:
    def __init__(self, w, h, xmin, xmax, ymin, ymax, ml=38, mr=10, mt=26, mb=30):
        self.w, self.h = w, h
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax
        self.ml, self.mr, self.mt, self.mb = ml, mr, mt, mb

    def X(self, x):
        return self.ml + (x - self.xmin) / (self.xmax - self.xmin) * (self.w - self.ml - self.mr)

    def Y(self, y):
        return self.mb + (y - self.ymin) / (self.ymax - self.ymin) * (self.h - self.mb - self.mt)


def _frame(d, ax, yticks, xticks, ysuffix=" %", xlabel="Années"):
    for yv in yticks:
        y = ax.Y(yv)
        d.add(Line(ax.ml, y, ax.w - ax.mr, y, strokeColor=LINE, strokeWidth=0.5))
        d.add(String(ax.ml - 6, y - 3, f"{yv:.0f}{ysuffix}".replace(" ", NB), fontName="Helvetica",
                     fontSize=7, fillColor=MUTED, textAnchor="end"))
    d.add(Line(ax.ml, ax.mb, ax.w - ax.mr, ax.mb, strokeColor=SLATE, strokeWidth=0.8))
    for xv in xticks:
        x = ax.X(xv)
        d.add(Line(x, ax.mb, x, ax.mb - 3, strokeColor=SLATE, strokeWidth=0.6))
        d.add(String(x, ax.mb - 12, f"{xv:g}", fontName="Helvetica", fontSize=7,
                     fillColor=MUTED, textAnchor="middle"))
    d.add(String((ax.ml + ax.w - ax.mr) / 2, 3, xlabel, fontName="Helvetica", fontSize=7,
                 fillColor=MUTED, textAnchor="middle"))


def _xticks(tmax):
    step = 1 if tmax <= 10 else (2 if tmax <= 20 else 5)
    ticks, t = [], 0
    while t <= tmax + 1e-9:
        ticks.append(t)
        t += step
    return ticks


def _legend(d, items, y, x0=0):
    """items = [(label, color, dashed)] ; ligne horizontale en haut du dessin."""
    x = x0
    for label, col, dashed in items:
        d.add(Line(x, y + 3, x + 14, y + 3, strokeColor=col, strokeWidth=1.8,
                   strokeDashArray=[3, 2] if dashed else None))
        d.add(String(x + 18, y, label, fontName="Helvetica", fontSize=7, fillColor=TEXT))
        x += 18 + stringWidth(label, "Helvetica", 7) + 14


def chart_outcomes(shares, brand_col, width=CONTENT_W):
    """Barre empilee unique : rappele / terme sans perte / perte en capital."""
    p_rap, p_ter, p_per = shares
    h = 66
    d = Drawing(width, h)
    segs = [("Rappelé par anticipation", p_rap, GREEN),
            ("Remboursé au terme, sans perte", p_ter, SLATE),
            ("Perte en capital au terme", p_per, RED)]
    x, bar_h, y = 0.0, 24, 28
    for label, p, col in segs:
        w = width * p
        if w <= 0:
            continue
        d.add(Rect(x, y, w, bar_h, fillColor=col, strokeColor=colors.white, strokeWidth=1))
        if p >= 0.05:
            d.add(String(x + w / 2, y + 8, _pct(p, 0), fontName="Helvetica-Bold", fontSize=10,
                         fillColor=colors.white, textAnchor="middle"))
        x += w
    lx = 0
    for label, p, col in segs:
        d.add(Rect(lx, 6, 8, 8, fillColor=col, strokeColor=None))
        txt = f"{label} ({_pct(p, 1)})"
        d.add(String(lx + 12, 7, txt, fontName="Helvetica", fontSize=7.5, fillColor=TEXT))
        lx += 12 + stringWidth(txt, "Helvetica", 7.5) + 16
    return d


def chart_recall(times, cum_pct, brand_col, width=CONTENT_W, height=170):
    times = np.asarray(times, dtype=float)
    cum = np.asarray(cum_pct, dtype=float)
    tmax = float(times.max())
    ax = _Axes(width, height, 0, tmax, 0, 100)
    d = Drawing(width, height)
    _frame(d, ax, [0, 20, 40, 60, 80, 100], _xticks(tmax))
    pts = [(ax.X(0), ax.Y(0))] + [(ax.X(t), ax.Y(c)) for t, c in zip(times, cum)]
    area = [pts[0]] + pts[1:] + [(ax.X(times[-1]), ax.Y(0))]
    flat = [v for p in area for v in p]
    d.add(Polygon(flat, fillColor=_mix(brand_col, 0.12), strokeColor=None))
    d.add(PolyLine([v for p in pts[1:] for v in p], strokeColor=brand_col, strokeWidth=2))
    for t, c in zip(times, cum):
        d.add(Circle(ax.X(t), ax.Y(c), 2.4, fillColor=colors.white, strokeColor=brand_col,
                     strokeWidth=1.4))
    # etiquette du dernier point
    d.add(String(ax.X(times[-1]) - 2, ax.Y(cum[-1]) + 7, _pct(cum[-1] / 100, 0),
                 fontName="Helvetica-Bold", fontSize=8, fillColor=brand_col, textAnchor="end"))
    return d


def chart_scenarios(times, paths, spot, barrier_path, recall_barrier, capital_barrier,
                    brand_col, width=CONTENT_W, height=215):
    times = np.asarray(times, dtype=float)
    paths = np.asarray(paths, dtype=float)
    t_axis = np.concatenate([[0.0], times])
    lv = np.concatenate([np.ones((len(paths), 1)), paths / spot], axis=1) * 100.0
    p5, p25, p50, p75, p95 = np.percentile(lv, [5, 25, 50, 75, 95], axis=0)

    cap = max(recall_barrier * 100 + 40, 220.0)       # evite qu'un 95e centile extreme ecrase le graphique
    ytop = min(max(float(p95.max()), recall_barrier * 100, 105), cap)
    ybot = min(float(p5.min()), capital_barrier * 100, 60)
    step = _nice_step(ytop - ybot, 5)
    y0 = np.floor(ybot / step) * step
    y1 = np.ceil(ytop / step) * step
    yticks = list(np.arange(y0, y1 + 1e-9, step))
    tmax = float(t_axis.max())
    p5, p25, p50, p75, p95 = [np.clip(v, y0, y1) for v in (p5, p25, p50, p75, p95)]
    ax = _Axes(width, height, 0, tmax, y0, y1)
    d = Drawing(width, height)
    _frame(d, ax, yticks, _xticks(tmax))

    def band(lo, hi, col):
        up = [(ax.X(t), ax.Y(v)) for t, v in zip(t_axis, hi)]
        dn = [(ax.X(t), ax.Y(v)) for t, v in zip(t_axis[::-1], lo[::-1])]
        d.add(Polygon([c for p in up + dn for c in p], fillColor=col, strokeColor=None))

    band(p5, p95, _mix(brand_col, 0.10))
    band(p25, p75, _mix(brand_col, 0.22))
    for series in (p5, p95):
        d.add(PolyLine([c for t, v in zip(t_axis, series) for c in (ax.X(t), ax.Y(v))],
                       strokeColor=SLATE, strokeWidth=0.9, strokeDashArray=[2, 2]))
    d.add(PolyLine([c for t, v in zip(t_axis, p50) for c in (ax.X(t), ax.Y(v))],
                   strokeColor=brand_col, strokeWidth=2))
    # niveau initial
    d.add(Line(ax.X(0), ax.Y(100), ax.X(tmax), ax.Y(100), strokeColor=MUTED, strokeWidth=0.7,
               strokeDashArray=[1, 2]))
    # barriere de rappel (en escalier si step-down)
    drawn = False
    if barrier_path is not None:
        bp = np.asarray(barrier_path, dtype=float)
        ok = ~np.isnan(bp)
        if ok.any():
            tt, bb = times[ok], bp[ok] * 100.0
            pts, prev_x = [], tt[0] - (tt[1] - tt[0] if len(tt) > 1 else 0.25)
            prev_x = max(prev_x, 0.0)
            pts += [ax.X(prev_x), ax.Y(bb[0])]
            for i in range(len(tt)):
                pts += [ax.X(tt[i]), ax.Y(bb[i])]
                if i + 1 < len(tt):
                    pts += [ax.X(tt[i]), ax.Y(bb[i + 1])]
            d.add(PolyLine(pts, strokeColor=GREEN, strokeWidth=1.5, strokeDashArray=[5, 3]))
            drawn = True
    if not drawn:
        d.add(Line(ax.X(0), ax.Y(recall_barrier * 100), ax.X(tmax), ax.Y(recall_barrier * 100),
                   strokeColor=GREEN, strokeWidth=1.5, strokeDashArray=[5, 3]))
    d.add(Line(ax.X(0), ax.Y(capital_barrier * 100), ax.X(tmax), ax.Y(capital_barrier * 100),
               strokeColor=RED, strokeWidth=1.5, strokeDashArray=[5, 3]))
    _legend(d, [("Médian", brand_col, False), ("Défavorable (5e centile)", SLATE, True),
                ("Favorable (95e centile)", SLATE, True), ("Barrière de rappel", GREEN, True),
                ("Barrière de capital", RED, True)], height - 12)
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
# Texte de synthese (deterministe, sans IA, sans conseil)
# ------------------------------------------------------------------
def build_summary(data):
    s = data["stats"]
    n = data["n_sims"]
    pa, pl, pm = s["prob_autocall"], s["prob_loss"], s["prob_maturity"]
    life = s["expected_life"]
    mat = data["maturite"]
    parts = [
        f"Sur {n:,} trajectoires simulées".replace(",", NB) + f", le produit est rappelé par anticipation "
        f"dans <b>{_pct(pa)}</b> des cas, pour une durée de vie moyenne de <b>{_fr(life, 1)}{NB}ans</b> "
        f"sur une maturité de {_fr(mat, 1)}{NB}ans.",
    ]
    if data["protection"]:
        parts.append(
            f"Le capital est entamé à l'échéance dans <b>{_pct(pl)}</b> des cas "
            f"(sous-jacent à moins de {_pct(data['barriere_capital'], 0)} de son niveau initial).")
    else:
        parts.append(f"Le produit n'offre pas de protection du capital : une perte à l'échéance est "
                     f"constatée dans <b>{_pct(pl)}</b> des cas.")
    parts.append(
        f"Le rendement annualisé moyen simulé est de <b>{_pct(s['ann_return_mean'], 2, sign=True)}</b>, "
        f"et dans les 5{NB}% de scénarios les moins favorables le remboursement tombe à "
        f"{_pct(s['p5_payoff'], 0)} du nominal.")
    return " ".join(parts)


# ------------------------------------------------------------------
# Construction du document
# ------------------------------------------------------------------
def _styles(brand_col):
    return {
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=22, leading=26,
                                textColor=brand_col, alignment=TA_LEFT),
        "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=8, leading=10,
                            textColor=brand_col, spaceBefore=14, spaceAfter=6, wordSpace=0),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=14, textColor=TEXT),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=7.5, leading=10.5,
                                textColor=MUTED),
        "kpi_l": ParagraphStyle("kpi_l", fontName="Helvetica", fontSize=7, leading=9, textColor=MUTED),
        "kpi_v": ParagraphStyle("kpi_v", fontName="Helvetica-Bold", fontSize=17, leading=21,
                                textColor=INK),
        "kpi_s": ParagraphStyle("kpi_s", fontName="Helvetica", fontSize=7, leading=9, textColor=MUTED),
        "k": ParagraphStyle("k", fontName="Helvetica", fontSize=8.5, leading=11, textColor=MUTED),
        "v": ParagraphStyle("v", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=INK),
        "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=MUTED),
        "td": ParagraphStyle("td", fontName="Helvetica", fontSize=8, leading=10.5, textColor=TEXT),
    }


def _section(text, st):
    return Paragraph(_esc(text).upper(), st["h"])


def _kpi_cards(data, st, brand_col):
    s = data["stats"]
    n = data["n_sims"]

    def err(p):
        return 1.96 * float(np.sqrt(max(p * (1 - p), 0.0) / n))

    cards = [
        ("COUPON ANNUEL VISÉ", _pct(data["coupon_annuel"], 2), data["nature_coupon_court"]),
        ("PROBABILITÉ DE RAPPEL", _pct(s["prob_autocall"]), f"± {_fr(err(s['prob_autocall']) * 100, 1)}{NB}pt (simulation)"),
        ("DURÉE DE VIE ESPÉRÉE", f"{_fr(s['expected_life'], 1)}{NB}ans", f"sur {_fr(data['maturite'], 1)}{NB}ans maximum"),
        ("PERTE EN CAPITAL", _pct(s["prob_loss"]), f"± {_fr(err(s['prob_loss']) * 100, 1)}{NB}pt (simulation)"),
    ]
    cells = []
    for label, val, sub in cards:
        cells.append([Paragraph(label, st["kpi_l"]), Paragraph(val, st["kpi_v"]),
                      Paragraph(_esc(sub), st["kpi_s"])])
    gap = 6
    w = (CONTENT_W - 3 * gap) / 4
    row, widths = [], []
    for i, c in enumerate(cells):
        t = Table([[c[0]], [c[1]], [c[2]]], colWidths=[w])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PANEL),
            ("LINEABOVE", (0, 0), (-1, 0), 2.2, brand_col),
            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
            ("TOPPADDING", (0, 1), (-1, 1), 1), ("BOTTOMPADDING", (0, 1), (-1, 1), 1),
            ("TOPPADDING", (0, 2), (-1, 2), 0), ("BOTTOMPADDING", (0, 2), (-1, 2), 8),
        ]))
        row.append(t)
        widths.append(w)
        if i < 3:
            row.append("")
            widths.append(gap)
    outer = Table([row], colWidths=widths)
    outer.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                               ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return outer


def _kv_table(pairs, st, brand_col):
    """Deux colonnes cle/valeur cote a cote."""
    half = (len(pairs) + 1) // 2
    left, right = pairs[:half], pairs[half:]
    right = right + [("", "")] * (len(left) - len(right))
    rows = []
    for (k1, v1), (k2, v2) in zip(left, right):
        rows.append([Paragraph(_esc(k1), st["k"]), Paragraph(_esc(v1), st["v"]), "",
                     Paragraph(_esc(k2), st["k"]), Paragraph(_esc(v2), st["v"])])
    cw = [CONTENT_W * 0.22, CONTENT_W * 0.25, CONTENT_W * 0.06, CONTENT_W * 0.22, CONTENT_W * 0.25]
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


def _dates_table(rows, st, brand_col):
    """rows = [(t_annees, date_str, cum_pct)] ; scinde en 2 blocs si long."""
    head = [Paragraph("ÉCHÉANCE", st["th"]), Paragraph("DATE INDICATIVE", st["th"]),
            Paragraph("RAPPEL CUMULÉ", st["th"])]

    def block(sub):
        body = [[Paragraph(f"{_fr(t, 2)}{NB}an{'s' if t > 1 else ''}", st["td"]),
                 Paragraph(_esc(ds), st["td"]),
                 Paragraph(f"<b>{_fr(c, 1)}{NB}%</b>", st["td"])] for t, ds, c in sub]
        tb = Table([head] + body, colWidths=[22 * mm, 28 * mm, 26 * mm], repeatRows=1)
        cmds = [("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("BACKGROUND", (0, 0), (-1, 0), PANEL2), ("LINEBELOW", (0, 0), (-1, 0), 0.8, brand_col)]
        for i in range(1, len(body) + 1):
            cmds.append(("LINEBELOW", (0, i), (-1, i), 0.3, LINE))
        tb.setStyle(TableStyle(cmds))
        return tb

    if len(rows) <= 10:
        return block(rows)
    half = (len(rows) + 1) // 2
    outer = Table([[block(rows[:half]), "", block(rows[half:])]],
                  colWidths=[76 * mm, CONTENT_W - 152 * mm, 76 * mm])
    outer.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                               ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return outer


def _logo_flowable(logo_bytes, max_h=13 * mm, max_w=45 * mm):
    if not logo_bytes:
        return None
    try:
        iw, ih = ImageReader(io.BytesIO(logo_bytes)).getSize()
        k = min(max_h / ih, max_w / iw)
        return Image(io.BytesIO(logo_bytes), width=iw * k, height=ih * k)
    except Exception:
        return None


def generate_pdf(data: dict, brand: dict) -> bytes:
    """Retourne le PDF (bytes) d'un produit analyse. Voir README en bas de fichier."""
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

    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=M_L, rightMargin=M_R, topMargin=M_T,
                          bottomMargin=M_B, title=f"Analyse - {data['titre']}",
                          author=cabinet or "Autocall Analyzer")
    frame = Frame(M_L, M_B, CONTENT_W, PAGE_H - M_T - M_B, leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame])])

    s = data["stats"]
    story = []

    # ----- En-tete -----
    sub_bits = [f"Sous-jacent : {data['sous_jacent']}", f"Maturité : {_fr(data['maturite'], 1)} ans",
                f"Lancement : {data['date_lancement'].strftime('%d/%m/%Y')}"]
    left_block = [Paragraph(_esc(data["titre"]), st["title"]),
                  Spacer(1, 3),
                  Paragraph(_esc("   |   ".join(sub_bits)), st["sub"])]
    if client:
        left_block += [Spacer(1, 2), Paragraph(f"Préparé pour : <b>{_esc(client)}</b>", st["sub"])]
    logo = _logo_flowable(brand.get("logo"))
    head = Table([[left_block, logo if logo else ""]], colWidths=[CONTENT_W - 50 * mm, 50 * mm])
    head.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT")]))
    story += [head, Spacer(1, 8), HRFlowable(width="100%", thickness=1.2, color=brand_col),
              Spacer(1, 14)]

    # ----- KPI -----
    story += [_kpi_cards(data, st, brand_col), Spacer(1, 14)]

    # ----- Synthese -----
    box = Table([[Paragraph("<b>Lecture des résultats</b><br/>" + build_summary(data), st["body"])]],
                colWidths=[CONTENT_W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PANEL2),
                             ("LINEBEFORE", (0, 0), (0, 0), 3, brand_col),
                             ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                             ("TOPPADDING", (0, 0), (-1, -1), 11), ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))
    story.append(box)

    # ----- Issues -----
    story.append(_section("Issues possibles du produit", st))
    story.append(chart_outcomes(data["shares"], brand_col))

    # ----- Caracteristiques -----
    story.append(_section("Caractéristiques du produit", st))
    story.append(_kv_table(data["caracteristiques"], st, brand_col))

    # ----- Scenarios (fin de page 1) -----
    cum = np.cumsum(np.asarray(data["prob_recall"], dtype=float)) * 100
    story.append(_section("Évolution possible du sous-jacent (base 100)", st))
    story.append(chart_scenarios(data["times"], data["paths"], data["spot"], data.get("barrier_path"),
                                 data["barriere_rappel"], data["barriere_capital"], brand_col,
                                 height=200))
    story.append(Paragraph(
        "La zone foncée contient la moitié des trajectoires simulées (du 25e au 75e centile), "
        "la zone claire en contient 90 % (du 5e au 95e).", st["small"]))

    # ----- Page 2 -----
    story.append(PageBreak())
    story.append(_section("Probabilité de rappel cumulée", st))
    story.append(chart_recall(data["times"], cum, brand_col))

    story.append(_section("Probabilité de rappel par date de constatation", st))
    story.append(_dates_table(data["dates"], st, brand_col))

    # ----- Hypotheses et avertissement -----
    h = data["hypotheses"]
    n_fmt = f"{data['n_sims']:,}".replace(",", NB)
    hyp_txt = (
        f"<b>Méthode.</b> Simulation de Monte Carlo, {n_fmt} trajectoires"
        f" (graine fixe, résultats reproductibles). {_esc(h['modele'])} "
        f"Les rendements sont simulés sous probabilité réelle : taux sans risque {_pct(h['r'], 1)} "
        f"+ prime de risque actions {_pct(h['prime'], 1)} = {_pct(h['mu'], 1)} par an (hypothèse). "
        f"Volatilité retenue : {_pct(h['vol'], 1)}. {_esc(h['vol_source'])} "
        f"Données de marché : {_esc(h['source_data'])}."
    )
    disc = (
        "<b>Avertissement.</b> Ce document est un support d'aide à la décision fondé sur des simulations "
        "quantitatives. Il ne constitue ni un conseil en investissement personnalisé, ni une offre "
        "contractuelle, ni une promesse de rendement. Les résultats dépendent des hypothèses "
        "ci-dessus et d'un modèle simplifié ; les performances passées et les projections ne préjugent "
        "pas des performances futures. Le produit est soumis au risque de crédit de l'émetteur, non "
        "modélisé ici. Seule la documentation officielle (brochure, DIC) fait foi."
    )
    story.append(Spacer(1, 12))
    story.append(KeepTogether([Paragraph(hyp_txt, st["small"]), Spacer(1, 6),
                               Paragraph(disc, st["small"])]))

    doc.build(story, canvasmaker=_make_canvas(left, foot_date, brand_col))
    return buf.getvalue()
