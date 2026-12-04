"""Replace the colorbar title glyphs 'log10_1_FDR' of devmdd_fig6.svg (text stored as DejaVu Sans Bold outlines) by '−log(FDR)'."""
import re, sys
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
src, dst, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
m = re.search(r'<g id="text_21">\s*<!-- log10_1_FDR -->\s*<g transform="translate\(([\d.]+) ([\d.]+)\) scale\(0\.12 -0\.12\)">.*?</g>\s*</g>', s, re.S)
assert m, 'title block not found'
x0, y0 = float(m.group(1)), float(m.group(2))
fp = FontProperties(family='DejaVu Sans', weight='bold')
w_old = TextPath((0, 0), 'log10_1_FDR', size=12, prop=fp).get_extents().x1
tp = TextPath((0, 0), new, size=12, prop=fp); ext = tp.get_extents()
xc = x0 + w_old / 2; xn = xc - (ext.x0 + ext.x1) / 2
d = []
for verts, code in tp.iter_segments():
    pts = ' '.join(f'{verts[i]:.3f} {verts[i+1]:.3f}' for i in range(0, len(verts), 2))
    d.append({1: 'M', 2: 'L', 3: 'Q', 4: 'C', 79: 'z'}[code] + (' ' + pts if code != 79 else ''))
block = (f'<g id="text_21">\n    <!-- {new} (edited 2026-12-02, was log10_1_FDR) -->\n'
         f'    <path transform="translate({xn:.3f} {y0:.3f}) scale(1 -1)" d="{" ".join(d)}" style="fill: #000000"/>\n   </g>')
open(dst, 'w').write(s[:m.start()] + block + s[m.end():])
print(f'old width {w_old:.1f} pt, new width {ext.x1 - ext.x0:.1f} pt, centre {xc:.1f}')
