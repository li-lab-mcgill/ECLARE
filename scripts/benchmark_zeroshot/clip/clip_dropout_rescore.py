"""
Re-embeds the target evaluation nuclei of saved CLIP teachers (clip_zs.py --save_teacher) with dropout active at inference (p = 0.3,
seeded as student_native.py: seed = replicate, + 17 * modality), to compare CLIP with the students under the same protocol (user request
2026-11-09). Writes <outroot>/<target>/<source>/<rep>/latents_target_eval.npz (paired targets), scored with evaluate_latents.py --native.
  python clip_dropout_rescore.py --teacher_dir <clip_teacher_nat<ID>> --outroot <clip_dropout_nat<ID>>
"""
import os, sys
from glob import glob
from argparse import ArgumentParser
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from io_utils import load_pair, save_native, REPLICATE_SEEDS
from clip_prep import EclarePrep
import torch
from eclare.models import CLIP

parser = ArgumentParser()
parser.add_argument('--teacher_dir', required=True)
parser.add_argument('--outroot', required=True)
args = parser.parse_args()
for path in sorted(glob(os.path.join(args.teacher_dir, '*', '*', '*', 'teacher.pt'))):
    rep_dir = os.path.dirname(path); rep = int(os.path.basename(rep_dir)); src = os.path.basename(os.path.dirname(rep_dir)); tgt = os.path.basename(os.path.dirname(os.path.dirname(rep_dir)))
    out = os.path.join(args.outroot, tgt, src, str(rep))
    if os.path.exists(os.path.join(out, 'latents_target_eval.npz')):
        continue
    os.makedirs(out, exist_ok=True)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    prep = EclarePrep.from_state(ck['prep'])
    model = CLIP(n_peaks=int(prep.peak_keep.sum()), n_genes=int(prep.hvg.sum()), **ck['params']); model.load_state_dict(ck['state_dict'])
    ev = load_pair(src, tgt, rep, parts=('target_eval',))['target_eval']
    model.eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.train()
    seed = REPLICATE_SEEDS[rep]; lat = []
    with torch.no_grad():
        for k, X in enumerate([prep.rna(ev['rna'].X), prep.atac(ev['atac'].X)]):
            torch.manual_seed(seed + 17 * k)
            lat.append(torch.cat([model(torch.from_numpy(X[i:i + 4096].toarray()).float(), modality=k)[0] for i in range(0, X.shape[0], 4096)]).numpy())
    save_native(out, tgt, ev, lat[0], lat[1])
    print('embedded', tgt, src, rep, flush=True)
