"""Fig. 5 latent sparsity: active units (> 0 after ReLU + L2), all-identical latent rows, per arm x (PFC_Zhu / MDD) x modality on the
published Fig. 5 nuclei. P = published kd_clip_mdd_07185908 (dropout on, seed 0 / off); N, N1, N2 = new-regime dmnew0-2 (eval).
  python fig5_latent_sparsity.py -> $OUTPATH/downstream/dev_mdd/new_regime/latent_sparsity.csv"""
import os, sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='2'
os.environ['MKL_THREADING_LAYER']='GNU'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
from common import load_student, embed
from dev_mdd import load_reference, raw_features
ref = load_reference(); feats = raw_features(ref)
arms = [('P_on','kd_clip_mdd_07185908:MDD/PFC_Zhu:0',True),('P_off','kd_clip_mdd_07185908:MDD/PFC_Zhu:0',False),
        ('N','kd_clip_mdd_dmnew0:MDD/PFC_Zhu:0',False),('N1','kd_clip_mdd_dmnew1:MDD/PFC_Zhu:0',False),('N2','kd_clip_mdd_dmnew2:MDD/PFC_Zhu:0',False)]
rows=[]
for name, spec, drop in arms:
    model,_ = load_student(spec)
    for (st,m),(mask,sub) in feats.items():
        z,za = embed(model, sub if m=='RNA' else None, sub if m=='ATAC' else None, dropout=drop, seed=0)
        Z = (z if m=='RNA' else za).numpy()
        act = (Z>1e-6).sum(1)
        r = np.round(Z,4); _,inv,cnt = np.unique(r,axis=0,return_inverse=True,return_counts=True)
        dup = cnt[inv]>1
        rows.append(dict(arm=name, part=f'{st}_{m}', n=len(Z), dim=Z.shape[1], med_active=np.median(act), q10=np.percentile(act,10),
            frac_le3=(act<=3).mean(), frac_dup=dup.mean(), n_dup_groups=int((cnt>1).sum()), largest=int(cnt.max()), frac_onehot=(act==1).mean()))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(os.environ.get('OUTPATH', '/home/mcb/users/dmannk/scMultiCLIP/outputs'), 'downstream', 'dev_mdd', 'new_regime', 'latent_sparsity.csv'), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
