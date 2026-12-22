"""Build report/report.pdf (A4, 11 pt, 2 pages) from results/metrics.json.
Usage: python report/make_report.py --name "Your Name" --study "Your programme" --code CV-041 --link https://github.com/user/repo"""
import argparse, html, json, re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="[Your name]")
ap.add_argument("--study", default="[Your study programme]")
ap.add_argument("--code", default="CV-XXX")
ap.add_argument("--link", default="https://github.com/[user]/cv-XXX-skin-lesion")
a = ap.parse_args()
m = json.load(open(ROOT / "results" / "metrics.json"))
M, cv, cnt, cls = m["methods"], m["cv"], m["counts"], m["classes"]
cm_ = m["confusion"]; mel, nv, bkl = cls.index("MEL"), cls.index("NV"), cls.index("BKL")
row = lambda mod, st: next(r for r in cv if r["model"] == mod and r["strategy"] == st)
svm = [row("SVM (RBF)", s) for s in ("No correction", "Class weighting", "Hybrid resampling")]
rf = [row("Random forest", s) for s in ("No correction", "Class weighting")]


def pipeline_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(6.9, 2.1)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    grey, blue, teal, gold = ("#F2F2F2", "#14365d"), ("#E6ECF4", "#14365d"), ("#DCEFEA", "#1f7a74"), ("#FFF4D6", "#a06a00")
    W, f = 14.5, m["funnel"]
    def box(x, y, w, text, col):
        ax.add_patch(FancyBboxPatch((x, y), w, 12, boxstyle="round,pad=0,rounding_size=1.2", fc=col[0], ec=col[1], lw=0.9))
        ax.text(x + w / 2, y + 6, text, ha="center", va="center", fontsize=6.4, linespacing=1.25)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", mutation_scale=7))
    top = [(grey, f"1 Data\n{sum(cnt):,} real images\n7 classes\n(synthetic excluded)"),
           (grey, f"2 Hold-out split\nstratified 80/20\nseed 42\n{m['n_train']:,} / {m['n_test']:,}"),
           (blue, "3 Pre-processing\nhair removal, median,\ncolour constancy,\nOtsu lesion mask"),
           (blue, f"4 Features\n{f[0]} handcrafted\n(colour, texture,\nshape, HOG)"),
           (blue, f"5 Selection\n|r| < 0.95: {f[2]}\nANOVA-F top {f[3]}\n(inside each fold)"),
           (blue, "6 Baseline models\nLR / SVM / RF x 3\nimbalance strategies\n3-fold CV")]
    xs = [i * (W + 2.6) for i in range(6)]
    for x, (col, t) in zip(xs, top):
        box(x, 17, W, t, col)
    for i in range(5):
        arrow(xs[i] + W, 23, xs[i + 1], 23)
    box(xs[2], 1, xs[4] + W - xs[2], "7 ResNet18 CNN (ImageNet weights)\n96x96 input, class-weighted loss, 12 epochs,\nflip / jitter augmentation, epoch chosen on validation", teal)
    box(xs[5], 1, W, f"8 Test set\n{m['n_test']:,} images\nused once\nmacro-F1, 95% CI,\nconfusion matrix", gold)
    ax.plot([xs[1] + W / 2] * 2, [17, 7], color="#333333", lw=0.9); arrow(xs[1] + W / 2, 7, xs[2], 7)
    arrow(xs[4] + W, 7, xs[5], 7); arrow(xs[5] + W / 2, 17, xs[5] + W / 2, 13)
    fig.savefig(path, dpi=300); plt.close(fig)


pipeline_figure(ROOT / "results" / "pipeline.png")
best_ep = max(m["history"], key=lambda h: h["f1"])["epoch"]
b, c, e = M["baseline"], M["cnn"], m["errors"]
sd = [r["f1_sd"] for r in svm]

body = ParagraphStyle("b", fontName="Helvetica", fontSize=11, leading=13.2, spaceAfter=2)
head = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", spaceBefore=5, textColor=colors.HexColor("#14365d"))
title = ParagraphStyle("t", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=16)
cap = ParagraphStyle("c", parent=body, fontSize=10, leading=12)
BLOCKS = []  # (style, text) / table / image records, reused for the Word copy
P = lambda t, s=body: (BLOCKS.append((s.name, t)), Paragraph(t, s))[1]


def IMG(path, w, h):
    BLOCKS.append(("img", str(path), w / cm))
    return Image(str(path), width=w, height=h)

story = [P("Skin-lesion classification under class imbalance", title),
         P(f"{a.name} &middot; {a.study} &middot; Project {a.code}"), P(f"GitHub: {a.link}"),
         P("1 &middot; Problem", head),
         P(f"I classify dermoscopic images into seven diagnostic classes ({', '.join(cls)}) for a decision-support setting in which "
           f"a rare, dangerous class (MEL) must not be swamped by the dominant benign class (NV). NV has {max(cnt):,} images and DF only "
           f"{min(cnt)}, a ratio of {max(cnt) / min(cnt):.1f}:1. Success means a higher macro-F1 than the handcrafted-feature baseline on one "
           f"untouched test set; accuracy is not the target because always predicting NV already gives {M['majority']['acc']:.3f}. "
           "Balanced accuracy and melanoma recall are secondary metrics."),
         P("2 &middot; Data", head),
         P(f"HAM10000 (Tschandl et al., 2018; doi:10.7910/DVN/DBW86T), supplied as a 64&times;64 JPEG archive: {sum(cnt):,} real images, 7 classes. "
           f"The archive also holds {m['synthetic_excluded']:,} synthetic images (augmented, denoised, normalized), all excluded: the augmented "
           "images are almost constant (pixel-wise standard deviation across images 1.7-2.7 against 28-37 for real images, measured on 300 images "
           "each of AKIEC and MEL), and the other two folders cannot be traced to their source images, so they could leak test images into training. "
           f"Split: stratified 80/20 hold-out, seed 42, {m['n_train']:,} training and {m['n_test']:,} test images; the test set was used once. "
           f"No lesion IDs were used, so the split is at image level."),
         P("3 &middot; Method", head),
         IMG(ROOT / "results" / "pipeline.png", 17 * cm, 17 * cm * 2.1 / 6.9),
         P("Figure 1. Pipeline. Both branches share one split; the test set is used once, after all choices are made.", cap)]
steps = [
    "Pre-processing: hair removal (black-hat 7&times;7, threshold 15, Telea inpainting), 3&times;3 median filter, Shades-of-Gray colour constancy (p = 6), Otsu lesion mask.",
    f"{m['funnel'][0]} handcrafted features: colour moments (RGB, HSV, Lab; lesion and skin), HSV histograms, GLCM (3 distances &times; 4 angles), LBP (P=8,R=1 and P=16,R=2), shape and asymmetry, HOG (8 orientations, 16&times;16 cells).",
    f"Selection, refitted inside every fold: variance filter, correlation filter |r| &lt; 0.95 ({m['funnel'][1]} to {m['funnel'][2]} features), ANOVA-F top {m['funnel'][3]}.",
    f"Baselines compared by 3-fold CV on the training set (macro-F1): logistic regression, SVM-RBF (C = 5), random forest (200 trees), each with no correction, class weights, or NV undersampling + SMOTE. Selected: {m['best_baseline']['model']} with {m['best_baseline']['strategy'].lower()} (CV macro-F1 {m['best_baseline']['f1']:.3f} &plusmn; {m['best_baseline']['f1_sd']:.3f}).",
    f"CNN: ResNet18 from ImageNet weights, 96&times;96 bicubic input, AdamW, one-cycle LR (max 1e-3), weight decay 0.05, batch 64, 12 epochs, label smoothing 0.05, loss weights proportional to sqrt(N/(7 n_c)), flips, transposition and brightness/contrast jitter; epoch {best_ep} chosen on 1/8 of the training set; 4-flip test-time augmentation.",
    "Evaluation: 95% intervals from 1,000 bootstrap resamples of the test set; all seeds fixed to 42."]
story += [P(f"{i}. {s}") for i, s in enumerate(steps, 1)]
story += [P("4 &middot; Results", head),
          P(f"Table 1. Held-out test set (n = {m['n_test']:,}). MEL rec. = melanoma recall.", cap)]
names = {"majority": "Majority class (always NV)", "baseline": "Handcrafted + SVM (baseline)", "cnn": "ResNet18 CNN (mine)"}
hdr = ["Method", "Acc.", "Bal. acc.", "Macro F1 (95% CI)", "AUC", "MCC", "MEL rec."]
data = [[Paragraph(f"<b>{h}</b>", body) for h in hdr]]
for k, r in M.items():
    t = lambda x: Paragraph(f"<b>{x}</b>" if k == "cnn" else x, body)
    data.append([t(names[k]), t(f"{r['acc']:.3f}"), t(f"{r['bacc']:.3f}"), t(f"{r['f1']:.3f} ({r['f1_ci'][0]:.3f}-{r['f1_ci'][1]:.3f})"),
                 t(f"{r['auc']:.3f}"), t(f"{r['mcc']:.3f}"), t(f"{r['mel_recall']:.3f}")])
BLOCKS.append(("table", [[c.text for c in r_] for r_ in data]))
tb = Table(data, colWidths=[4.9 * cm, 1.5 * cm, 1.9 * cm, 3.8 * cm, 1.4 * cm, 1.5 * cm, 1.9 * cm])
tb.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf4")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
story += [tb, Spacer(1, 4), IMG(ROOT / "results" / "confusion_matrix.png", 6.6 * cm, 6.6 * cm * 4.1 / 4.6),
          P("Figure 2. CNN confusion matrix on the test set (rows: true class).", cap),
          P("5 &middot; Analysis", head)]
story += [P(f"<b>Worked:</b> the CNN raises macro-F1 from {b['f1']:.3f} to {c['f1']:.3f} and balanced accuracy from {b['bacc']:.3f} to {c['bacc']:.3f}"
            + (f"; the 95% intervals ({b['f1_ci'][0]:.3f}-{b['f1_ci'][1]:.3f} vs {c['f1_ci'][0]:.3f}-{c['f1_ci'][1]:.3f}) do not overlap." if b['f1_ci'][1] < c['f1_ci'][0] else ".")
            + f" Imbalance handling mattered mainly for the random forest (macro-F1 {rf[0]['f1']:.3f} without correction, {rf[1]['f1']:.3f} with class weights); "
            f"for the selected SVM it moved macro-F1 by under 0.01 ({svm[0]['f1']:.3f} / {svm[1]['f1']:.3f} / {svm[2]['f1']:.3f} for none / weights / resampling, SD {min(sd):.3f}-{max(sd):.3f}), "
            f"although balanced accuracy rose from {svm[0]['bacc']:.3f} to {svm[2]['bacc']:.3f} with resampling."),
          P(f"<b>Failed:</b> melanoma recall is only {c['mel_recall']:.3f}: {cm_[mel][nv]} of {sum(cm_[mel])} test melanomas are labelled NV, and {cm_[bkl][mel]} BKL images are labelled MEL. "
            + " ".join(f"Failure {i}: {x['file'].split('.')[0]}, {x['true']} predicted {x['pred']} (p = {x['conf']:.2f})." for i, x in enumerate(e, 1))
            + f" I suspect that at 64&times;64 pixels the detail separating these classes is lost and that NV outnumbers MEL {cnt[nv] / cnt[mel]:.1f}:1 in training; I did not test this."),
          IMG(ROOT / "results" / "failures.png", 7.4 * cm, 7.4 * cm * 2.9 / 5.2),
          P("6 &middot; Limits &amp; next step", head),
          P("<b>Limit:</b> the images are only 64&times;64 and the split is at image level, so scores are probably optimistic and fine melanoma detail is missing; "
            "all numbers come from one split and one seed. <b>Next step:</b> add HAM10000_metadata.csv to data/ so that src/prepare_data.py splits by lesion_id, then re-run both models and compare melanoma recall.")]
i0 = next(i for i, f in enumerate(story) if isinstance(f, Paragraph) and f.text.startswith("4 &middot; Results"))
story[i0:i0 + 3] = [KeepTogether(story[i0:i0 + 3])]
SimpleDocTemplate(str(ROOT / "report" / "report.pdf"), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                  topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Skin-lesion classification under class imbalance",
                  author=a.name).build(story)


# ---- Word copy (same text, A4, 11 pt) ----
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm as C, Pt, RGBColor

d = Document()
sec = d.sections[0]
sec.page_width, sec.page_height = C(21), C(29.7)
sec.left_margin = sec.right_margin = C(2)
sec.top_margin = sec.bottom_margin = C(1.9)
for name, size, bold, color, before in (("Normal", 11, False, None, 0), ("Heading 1", 11, True, "14365D", 6)):
    st = d.styles[name]
    st.font.name, st.font.size, st.font.bold = "Arial", Pt(size), bold
    if color:
        st.font.color.rgb = RGBColor.from_string(color)
    fonts = st.element.rPr.rFonts
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + attr), None)
    fonts.set(qn("w:eastAsia"), "Arial")
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(2)
    st.paragraph_format.keep_with_next = name != "Normal"


def runs(par, text, size=11, bold=False):
    for part in re.split(r"(<b>.*?</b>)", text):
        t = html.unescape(re.sub(r"</?[a-z]+>", "", part))
        if t:
            r = par.add_run(t)
            r.bold, r.font.size = (True if bold or part.startswith("<b>") else None), Pt(size)


widths = [4.8, 1.4, 1.9, 3.8, 1.4, 1.5, 1.9]
for blk in BLOCKS:
    if blk[0] == "img":
        par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER; par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(blk[1], width=C(blk[2]))
    elif blk[0] == "table":
        t = d.add_table(rows=len(blk[1]), cols=7); t.style = "Table Grid"; t.autofit = False
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, w_ in enumerate(widths):
            t.columns[j].width = C(w_)
        for i, row in enumerate(blk[1]):
            for j, txt in enumerate(row):
                cell = t.cell(i, j); cell.width = C(widths[j])
                cell.paragraphs[0].paragraph_format.space_after = Pt(0)
                cell.paragraphs[0].paragraph_format.keep_with_next = i < len(blk[1]) - 1
                runs(cell.paragraphs[0], txt)
                if i == 0:
                    shd = OxmlElement("w:shd")
                    for k_, v_ in (("val", "clear"), ("color", "auto"), ("fill", "E6ECF4")):
                        shd.set(qn("w:" + k_), v_)
                    cell._tc.get_or_add_tcPr().append(shd)
    else:
        par = d.add_paragraph(style="Heading 1" if blk[0] == "h" else "Normal")
        runs(par, blk[1], {"t": 14, "c": 10}.get(blk[0], 11), blk[0] == "t")
        if blk[0] == "c":
            par.paragraph_format.keep_with_next = blk[1].startswith("Table")
d.core_properties.title, d.core_properties.author = "Skin-lesion classification under class imbalance", a.name
d.save(str(ROOT / "report" / "report.docx"))
