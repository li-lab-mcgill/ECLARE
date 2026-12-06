"""Number quoted in the response to reviewers and the SI: ECLARE built from several seeds of one source vs KD-CLIP with that source (pairing score
difference and wins), from the student_regime leaves. Prints the summary."""
import os, sys
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D); sys.path.insert(0, os.path.dirname(D))
import pandas as pd
from summarize_ensembles import leaves, SR, P
C = '+otfused+fraw'
kd = leaves(os.path.join(SR, f'kdclip_{P}'))
print(kd.head(3).to_string()); 
for W in ['', '+wloso']:
    es = leaves(os.path.join(SR, f'eclareseed_{P}{C}{W}'))
    m = es.merge(kd, on=['target', 'source', 'rep'], suffixes=('_s', '_k'))
    d = m.pair_s - m.pair_k
    print(W or 'uniform', 'n', len(m), 'mean diff %.4f' % d.mean(), 'wins', (d > 0).sum(), 'sources', sorted(es.source.unique())[:4])
