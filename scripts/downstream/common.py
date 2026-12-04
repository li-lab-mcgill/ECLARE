"""
Shared helpers of the downstream-analysis pipelines (scripts/downstream/).

The pipelines re-run the manuscript's student-dependent downstream analyses for an arbitrary student model, with the
inference mode (dropout on / off) and the random seed made explicit, so that the published models and models trained
under another regime can be compared on the same footing. The computations themselves are those of
eclare.post_hoc_utils / eclare.data_utils, as used for the published figures; nothing is re-implemented here beyond
the bookkeeping (which nuclei, which model, which seed).
"""
import os
import sys
import zlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ECLARE_ROOT = os.path.dirname(os.path.dirname(HERE))


def setup_env():
    """ECLARE_ROOT / OUTPATH / DATAPATH from config/config.yaml, unless already set in the environment."""
    if not all(os.environ.get(k) for k in ['ECLARE_ROOT', 'OUTPATH', 'DATAPATH']):
        config_path = os.path.join(ECLARE_ROOT, 'config')
        sys.path.insert(0, config_path)
        from export_env_variables import export_env_variables
        export_env_variables(config_path)
    return os.environ['ECLARE_ROOT'], os.environ['OUTPATH'], os.environ['DATAPATH']


def stable_seed(base_seed, *names):
    """Deterministic seed for a named unit of work (independent of thread / process scheduling)."""
    return (int(base_seed) * 1000003 + zlib.crc32('|'.join(map(str, names)).encode())) % (2 ** 31 - 1)


## ---------------------------------------------------------------- student models

def load_student(spec, device='cpu'):
    """
    Load a student dual encoder. `spec` is one of
      <job dir>:<replicate>             e.g. eclare_mdd_16103846:0          -> $OUTPATH/<job dir>/MDD/<replicate>/model_uri.txt
      <job dir>:<target>/<...>:<rep>    e.g. kd_clip_mdd_07185908:MDD/PFC_Zhu:0
      /abs/path/to/model_uri.txt
      harness:<leaf dir>                 harness student (student_native.py --save_model; relative to $OUTPATH), see harness_student.py
    Models are the TorchScript modules logged with MLflow by scripts/eclare_scripts/eclare_run.py. The encoders are rebuilt
    as a plain eclare.models.CLIP module with the logged weights (checked to give the same embeddings as the TorchScript
    module), so that the dropout mode is set explicitly by embed() and no TorchScript state is involved.
    Returns (model, info dict). The dropout mode is NOT set here: see embed().
    """
    if spec.startswith('harness:'):  # harness student (student_native.py --save_model): latents of every nucleus, looked up by barcode
        from harness_student import LatentTable
        leaf = spec.split(':', 1)[1]
        if not os.path.isabs(leaf):
            leaf = os.path.join(setup_env()[1], leaf)
        return LatentTable(leaf), {'spec': spec, 'leaf': leaf, 'harness': True}
    import mlflow
    from glob import glob
    from eclare.models import CLIP
    _, outpath, _ = setup_env()
    if os.path.isabs(spec):
        uri_path = spec
    else:
        parts = spec.split(':')
        job, rep = parts[0], parts[-1]
        target = parts[1] if len(parts) == 3 else 'MDD'
        uri_path = os.path.join(outpath, job, target, rep, 'model_uri.txt')
    with open(uri_path) as f:
        uris = f.read().strip().splitlines()
    run_id = uris[0].split('/')[1]
    model_dirs = glob(os.path.join(os.environ['ECLARE_ROOT'], 'mlruns', '*', run_id, 'artifacts', '*_model'))
    if not model_dirs and len(uris) > 1:
        model_dirs = [uris[1].replace('file://', '')]
    assert model_dirs, f'no MLflow model found for {uri_path}'
    scripted = mlflow.pytorch.load_model(f'file://{model_dirs[0]}', map_location='cpu')
    params_dir = os.path.join(os.path.dirname(os.path.dirname(model_dirs[0])), 'params')
    params = {p: open(os.path.join(params_dir, p)).read() for p in os.listdir(params_dir)} if os.path.isdir(params_dir) else {}

    state = {k: v for k, v in scripted.state_dict().items() if k.startswith(('rna_to_core.', 'atac_to_core.'))}
    rna_weights = [v for k, v in state.items() if k.startswith('rna_to_core.') and k.endswith('.weight')]
    atac_weights = [v for k, v in state.items() if k.startswith('atac_to_core.') and k.endswith('.weight')]
    dropout_p = float(params.get('dropout_p', 0.3))
    model = CLIP(n_peaks=atac_weights[0].shape[1], n_genes=rna_weights[0].shape[1], decoder_loss=None,
                 num_units=rna_weights[0].shape[0], num_layers=len(rna_weights), dropout_p=dropout_p,
                 final_activation=params.get('final_activation', 'relu'), final_dropout_position=params.get('final_dropout_position', 'after_relu'))
    model.load_state_dict(state, strict=True)
    info = {'spec': spec, 'uri_path': uri_path, 'run_id': run_id, 'model_dir': model_dirs[0], 'params': params, 'dropout_p': dropout_p,
            'num_units': int(rna_weights[0].shape[0]), 'num_layers': len(rna_weights)}
    return model.to(device).eval(), info


def embed(model, rna, atac, dropout, seed=None, device='cpu', chunk=2048):
    """
    L2-normalised student embeddings of the nuclei of two AnnData objects (RNA first, then ATAC).
      dropout=True   train mode: dropout active, as in the downstream analyses of the manuscript (stochastic; seeded here)
      dropout=False  eval mode: deterministic
    Either of rna / atac can be None. Returns torch tensors on the CPU.
    Harness students (load_student('harness:<leaf>')) are looked up by barcode in their precomputed inference-mode latents; they have no
    dropout at inference by design, so dropout=True is refused for them.
    """
    if hasattr(model, 'lookup'):
        assert not dropout, 'harness students are embedded with dropout off'
        return tuple(None if ad is None else torch.nn.functional.normalize(model.lookup(ad.obs_names, m).float(), p=2, dim=1)
                     for ad, m in [(rna, 0), (atac, 1)])
    model = model.to(device)
    model.train(bool(dropout))
    if seed is not None:
        torch.manual_seed(int(seed))
    out = []
    with torch.no_grad():
        for ad, modality in [(rna, 0), (atac, 1)]:
            if ad is None:
                out.append(None); continue
            z = []
            for i in range(0, ad.n_obs, chunk):
                X = ad.X[i:i + chunk]
                X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
                z.append(model(torch.from_numpy(X).float().to(device), modality=modality)[0].cpu())
            out.append(torch.nn.functional.normalize(torch.cat(z), p=2, dim=1))
    model.eval()
    return out[0], out[1]


## ---------------------------------------------------------------- pairing

def two_step_ot_pairing(rna_latents, atac_latents):
    """
    Two-step optimal-transport pairing of the published analyses (eclare.post_hoc_utils.differential_grn_analysis with
    ot_alignment_type='all', and cell_gap_ot): cost = 1 - cosine similarity; a first OT plan identifies the excess nuclei of
    the larger modality (lowest maximal transport mass), which are dropped; a second OT on the balanced sets gives the
    one-to-one pairing.
    Returns (rna_idx, atac_idx, value): nucleus rna_idx[k] is paired with nucleus atac_idx[k]; value = OT cost of step 2.
    """
    from ot import solve as ot_solve
    rna_latents = torch.nn.functional.normalize(rna_latents, p=2, dim=1)
    atac_latents = torch.nn.functional.normalize(atac_latents, p=2, dim=1)
    rna_idx, atac_idx = np.arange(len(rna_latents)), np.arange(len(atac_latents))
    logits = atac_latents @ rna_latents.T
    gap = abs(len(atac_latents) - len(rna_latents))
    if gap > 0:
        plan = ot_solve(1 - logits).plan
        if logits.shape[0] > logits.shape[1]:
            keep = plan.max(1).values.argsort(stable=True)[gap:].sort().values.numpy()
            atac_idx, atac_latents = atac_idx[keep], atac_latents[keep]
        else:
            keep = plan.max(0).values.argsort(stable=True)[gap:].sort().values.numpy()
            rna_idx, rna_latents = rna_idx[keep], rna_latents[keep]
        logits = atac_latents @ rna_latents.T
    res = ot_solve(1 - logits)
    order = res.plan.argmax(axis=0).numpy()  # ATAC nucleus receiving most mass from each RNA nucleus
    return rna_idx, atac_idx[order], float(res.value_linear)


def random_pairing(n_rna, n_atac, seed):
    """Negative control: nuclei paired at random (within the group at hand); the excess nuclei of the larger modality are dropped at random."""
    rng = np.random.default_rng(seed)
    n = min(n_rna, n_atac)
    rna_idx = np.sort(rng.choice(n_rna, n, replace=False))
    atac_idx = rng.permutation(n_atac)[:n]
    return rna_idx, atac_idx, float('nan')
