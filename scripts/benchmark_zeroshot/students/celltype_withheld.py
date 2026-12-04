"""
Cell types absent from the teachers' or the student's training data (user request 2026-11-11; Theme D: R2.1, R3.3). Microglia (with the
other immune nuclei) are the withheld type: present in all four paired brain datasets (2.7-10% of nuclei), transcriptionally and
epigenetically distinct, i.e. a rare-population scenario.
Scenarios (paired targets, evaluation nuclei unchanged, i.e. the target's microglia are always evaluated):
  teachers without microglia  clip_teacher_nomic08111004 (every source's immune nuclei removed): target-only cell type for the teachers;
                              students eclarenomic (no teacher has seen microglia), eclarenomic1 (one of three has not), kdclipnomic
  ATAC training without microglia  student trained with the target's ATAC immune nuclei removed (config noMicATAC): composition mismatch
                              between the modalities, the case where the new regime's MMD overlap term could force microglia RNA nuclei
                              onto other ATAC cell types
Metrics on the evaluation nuclei, for microglia (mic_*) and for all other nuclei (other_*):
  foscttm  1-FOSCTTM of the nuclei of the group against all nuclei of the other modality (ties half)
  nn_ct    the nearest cross-modal neighbour has the same cell type (both directions)
  mic_to   for microglia RNA nuclei: share of nearest ATAC neighbours that are microglia (= recall), and the most frequent other type
  shared_* foscttm / nn_ct with microglia removed from both modalities (the shared types; source-only-type scenario noMic)
  python celltype_withheld.py [--reps 0]  -> $OUTPATH/student_regime/celltype_withheld/{long.csv, summary.md}
"""
import os
import sys
from argparse import ArgumentParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from io_utils import native_splits, OUTPATH, DATASETS

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ID = '08111004'
SR = os.path.join(OUTPATH, 'student_regime')
P = 'p0+mmd10+mid'
IMMUNE = {'Microglia', 'Micro', 'immune', 'Micro P2RY12 APBB1IP', 'Micro P2RY12 GLDN', 'Micro P2RY12 CCL3', 'Macro F13A1 COLEC12', 'T SKAP1 CD247'}
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def arms(T, r):
    others = [d for d in DATASETS if d != T]
    out = []
    for s in others:
        out += [('CLIP teacher', s, os.path.join(OUTPATH, f'clip_teacher_nat{ID}', T, s, str(r))),
                ('CLIP teacher without microglia', s, os.path.join(OUTPATH, f'clip_teacher_nomic{ID}', T, s, str(r))),
                ('KD-CLIP (new regime)', s, os.path.join(SR, f'kdclip_{P}', T, s, str(r))),
                ('KD-CLIP, teacher without microglia', s, os.path.join(SR, f'kdclipnomic_{P}', T, s, str(r))),
                ('ECLARE, one teacher without microglia', s, os.path.join(SR, f'eclarenomic1_{P}', T, f'nomic_{s}', str(r))),
                ('ECLARE consensus OT, one teacher without microglia', s, os.path.join(SR, f'eclarenomic1_{P}+otfused+fraw', T, f'nomic_{s}', str(r)))]
    out += [('ECLARE (new regime)', 'all', os.path.join(SR, f'eclare_{P}', T, 'all', str(r))),
            ('ECLARE consensus OT (new regime)', 'all', os.path.join(SR, f'eclare_{P}+otfused+fraw', T, 'all', str(r))),
            ('ECLARE, no teacher has seen microglia', 'all', os.path.join(SR, f'eclarenomic_{P}', T, 'all', str(r))),
            ('ECLARE consensus OT, no teacher has seen microglia', 'all', os.path.join(SR, f'eclarenomic_{P}+otfused+fraw', T, 'all', str(r))),
            ('ECLARE (new regime), ATAC training without microglia', 'all', os.path.join(SR, f'eclare_{P}+noMicATAC', T, 'all', str(r))),
            ('ECLARE consensus OT, ATAC training without microglia', 'all',
             os.path.join(SR, f'eclare_{P}+otfused+fraw+noMicATAC', T, 'all', str(r))),
            ('ECLARE, MMD weight 3', 'all', os.path.join(SR, 'eclare_p0+mmd3+mid', T, 'all', str(r))),
            ('ECLARE, MMD weight 3, ATAC training without microglia', 'all',
             os.path.join(SR, 'eclare_p0+mmd3+mid+noMicATAC', T, 'all', str(r))),
            ('ECLARE (new regime), target training without microglia (source-only type)', 'all', os.path.join(SR, f'eclare_{P}+noMic', T, 'all', str(r))),
            ('ECLARE consensus OT, target training without microglia (source-only type)', 'all',
             os.path.join(SR, f'eclare_{P}+otfused+fraw+noMic', T, 'all', str(r))),
            ('ECLARE (published regime, dropout on)', 'all', os.path.join(OUTPATH, f'eclare_nat{ID}', T, 'all', str(r))),
            ('ECLARE (published regime, dropout on), ATAC training without microglia', 'all',
             os.path.join(SR, 'eclare_noMicATAC__drop', T, 'all', str(r)))]
    return out


def group_metrics(C, lab, mask):
    """C: RNA x ATAC similarities of paired nuclei; lab: cell-type codes; mask: nuclei of the group (same rows/columns)"""
    d = C.diagonal()
    r = ((C > d[:, None]).float().sum(1) + 0.5 * ((C == d[:, None]).float().sum(1) - 1)) / (C.shape[1] - 1)
    c = ((C > d[None, :]).float().sum(0) + 0.5 * ((C == d[None, :]).float().sum(0) - 1)) / (C.shape[0] - 1)
    nn_r = lab[C.argmax(1)] == lab; nn_a = lab[C.argmax(0)] == lab
    return {'foscttm': float(1 - 0.5 * (r[mask].mean() + c[mask].mean())), 'nn_ct': float(0.5 * (nn_r[mask].float().mean() + nn_a[mask].float().mean()))}


def main():
    p = ArgumentParser()
    p.add_argument('--targets', nargs='+', default=DATASETS)
    p.add_argument('--reps', nargs='+', type=int, default=[0])
    p.add_argument('--outdir', default=os.path.join(SR, 'celltype_withheld'))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rows = []
    for T in a.targets:
        for r in a.reps:
            _, ev, meta = native_splits(T, r)
            def lat(leaf):
                f = os.path.join(leaf, 'latents_target_eval.npz')
                if not os.path.exists(f):
                    return None
                z = np.load(f, allow_pickle=True)
                return z['barcodes'].astype(str), np.asarray(z['rna'], dtype=np.float32), np.asarray(z['atac'], dtype=np.float32)

            def score(name, src, bc, Rn, An):
                ct = meta['rna'].loc[bc, 'cell_type'].astype(str).values
                codes = {c: i for i, c in enumerate(sorted(set(ct)))}
                lab = torch.tensor([codes[c] for c in ct], device=dev)
                mic = torch.tensor(np.isin(ct, list(IMMUNE)), device=dev)
                R = F.normalize(torch.from_numpy(Rn).float().to(dev), dim=1); A = F.normalize(torch.from_numpy(An).float().to(dev), dim=1)
                C = R @ A.T
                m1, m0 = group_metrics(C, lab, mic), group_metrics(C, lab, ~mic)
                ## shared types only: microglia removed from both modalities (rows and columns), the source-only-type comparison
                sh = ~mic
                ms = group_metrics(C[sh][:, sh], lab[sh], torch.ones(int(sh.sum()), dtype=torch.bool, device=dev))
                nn = C[mic].argmax(1).cpu().numpy()
                to = pd.Series(ct[nn]).value_counts(normalize=True)
                rec = float(np.isin(ct[nn], list(IMMUNE)).mean())
                other = to[[k for k in to.index if k not in IMMUNE]]
                rows.append({'target': T, 'rep': r, 'arm': name, 'source': src, 'n_mic': int(mic.sum()),
                             'mic_foscttm': m1['foscttm'], 'mic_nn_ct': m1['nn_ct'], 'other_foscttm': m0['foscttm'], 'other_nn_ct': m0['nn_ct'],
                             'shared_foscttm': ms['foscttm'], 'shared_nn_ct': ms['nn_ct'], 'mic_recall': rec, 'mic_top_other': (other.index[0] if len(other) else '-'),
                             'mic_top_other_share': (float(other.iloc[0]) if len(other) else 0.)})

            for name, src, leaf in arms(T, r):
                x = lat(leaf)
                if x is not None:
                    score(name, src, *x)
            ## matrix level (no training): the average of the teachers' RNA-ATAC cosine similarities, i.e. the consensus-OT input, equals
            ## the cosine of the concatenated unit-norm teacher latents / sqrt(k); with all / one / none of the teachers lacking microglia
            others = [d for d in DATASETS if d != T]
            nat = {s: lat(os.path.join(OUTPATH, f'clip_teacher_nat{ID}', T, s, str(r))) for s in others}
            nom = {s: lat(os.path.join(OUTPATH, f'clip_teacher_nomic{ID}', T, s, str(r))) for s in others}
            def fused(parts):
                if any(p_ is None for p_ in parts):
                    return None
                bc = parts[0][0]
                Rs, As = [], []
                for b_, R_, A_ in parts:
                    ix = pd.Index(b_).get_indexer(bc); assert (ix >= 0).all()
                    Rs.append(R_[ix] / np.linalg.norm(R_[ix], axis=1, keepdims=True).clip(1e-12))
                    As.append(A_[ix] / np.linalg.norm(A_[ix], axis=1, keepdims=True).clip(1e-12))
                return bc, np.concatenate(Rs, 1) / np.sqrt(len(parts)), np.concatenate(As, 1) / np.sqrt(len(parts))
            x = fused([nat[s] for s in others])
            if x is not None:
                score('Average of the 3 teachers (matrix level)', 'all', *x)
            x = fused([nom[s] for s in others])
            if x is not None:
                score('Average of 3 teachers without microglia (matrix level)', 'all', *x)
            for s in others:
                x = fused([nom[s] if s2 == s else nat[s2] for s2 in others])
                if x is not None:
                    score('Average, one teacher without microglia (matrix level)', s, *x)
            print(f'{T} rep {r}: {len(rows)} rows', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.outdir, 'long.csv'), index=False)
    s = df.groupby(['arm', 'target'], sort=False)[['mic_foscttm', 'mic_nn_ct', 'mic_recall', 'other_foscttm', 'other_nn_ct', 'shared_foscttm', 'shared_nn_ct']].mean()
    s = s.groupby('arm', sort=False).mean()
    md = ['# Cell types absent from the training data (Theme D)', '', 'Microglia / immune nuclei of the target evaluation nuclei vs all '
          'other nuclei; mean over targets (and sources) of the available replicates.', '', s.round(3).to_markdown(), '']
    open(os.path.join(a.outdir, 'summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
