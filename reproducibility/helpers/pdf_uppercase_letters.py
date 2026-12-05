"""Uppercase the panel letters of three published SI figures whose source pipelines are not re-run (2026-12-04):
CORAL figures dev_figS1_* (ordinal_post_hoc.py dev_figS1; panel letters a/b and suptitle 'a. X - b. Y') and devmdd_figS3
(pychromVAR; pydeseq2_developmental_analysis.py devmdd_figS3; bold 'a.'-'h.' before each title). The lowercase text spans are
removed by redaction (text only; images and vector art untouched) and redrawn in uppercase with the same font (DejaVu Sans Bold,
matplotlib's bundled TTF), size and baseline; centred spans are re-centred. The source scripts were changed to draw uppercase.
usage: PYTHONPATH=<pymupdf> python pdf_uppercase_letters.py <in.pdf> <out.pdf>"""
import sys, fitz, matplotlib
from pathlib import Path
FONT = str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans-Bold.ttf')
f = fitz.Font(fontfile=FONT)
src, dst = sys.argv[1], sys.argv[2]
doc = fitz.open(src); page = doc[0]
todo = []
for b in page.get_text('dict')['blocks']:
    for l in b.get('lines', []):
        for s in l['spans']:
            t = s['text']
            if 'Bold' not in s['font']:
                continue
            if t.strip() in list('abcdefgh') or t.strip() in [c + '.' for c in 'abcdefgh'] or (t.startswith(('a. ',)) and ' - b. ' in t):
                new = t.upper() if len(t.strip()) <= 2 else t.replace('a. ', 'A. ', 1).replace(' - b. ', ' - B. ', 1)
                todo.append((fitz.Rect(s['bbox']), fitz.Point(s['origin']), s['size'], t, new))
for r, o, size, t, new in todo:
    page.add_redact_annot(r + (0.5, 0.5, -0.5, -0.5))
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE, text=fitz.PDF_REDACT_TEXT_REMOVE)
for r, o, size, t, new in todo:
    x = o.x
    if len(t.strip()) > 2:  # centred suptitle: keep its centre
        x = o.x - (f.text_length(new, size) - f.text_length(t, size)) / 2
    page.insert_text((x, o.y), new, fontsize=size, fontfile=FONT, fontname='DVSB')
    print(f'{t!r} -> {new!r} at ({x:.1f}, {o.y:.1f}), {size:.0f} pt')
doc.subset_fonts()
doc.save(dst, garbage=3, deflate=True)
