"""
GRCh38 gene coordinates for the zero-shot benchmark (peaks of all four datasets are GRCh38), from gencode v38:
writes <inputs_dir>/gene_coords_grch38.tsv with gene_name, chrom, chromStart (0-based), chromEnd, strand, gene_type (first entry per gene name).
Used for the GLUE guidance graph, scCross / scJoint gene activity and the scDART gene-peak prior.
"""
import os
import sys
import re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from io_utils import GTF_GRCH38, INPUTS_DIR

import pandas as pd

out = os.path.join(INPUTS_DIR, 'gene_coords_grch38.tsv')
if os.path.exists(out):
    sys.exit(0)
rows = []
with open(GTF_GRCH38) as f:
    for line in f:
        if line.startswith('#'):
            continue
        fields = line.rstrip('\n').split('\t')
        if fields[2] != 'gene':
            continue
        name = re.search(r'gene_name "([^"]+)"', fields[8]).group(1)
        gtype = re.search(r'gene_type "([^"]+)"', fields[8]).group(1)
        rows.append((name, fields[0], int(fields[3]) - 1, int(fields[4]), fields[6], gtype))
coords = pd.DataFrame(rows, columns=['gene_name', 'chrom', 'chromStart', 'chromEnd', 'strand', 'gene_type']).drop_duplicates('gene_name', keep='first')
os.makedirs(INPUTS_DIR, exist_ok=True)
coords.to_csv(out, sep='\t', index=False)
print(f'{len(coords)} genes -> {out}')
