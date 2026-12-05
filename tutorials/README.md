# Tutorials

| Notebook | Content |
|---|---|
| [`01_quickstart.ipynb`](01_quickstart.ipynb) | Harmonise features, train teachers on paired datasets, train an ECLARE student on an unpaired target, evaluate (1-FOSCTTM, modality mixing, label transfer), visualise, save / load |
| [`02_student_options.ipynb`](02_student_options.ipynb) | KD-CLIP vs ECLARE, original vs revised settings, teacher weights, the MMD term, batch terms; reference table of the options; checklist for your own data |
| [`03_downstream.ipynb`](03_downstream.ipynb) | Cross-modal pairing, label transfer and enhancer–gene links on metacells, compared with the true and a random pairing |

The notebooks are committed with their outputs. To run them:

```bash
pip install "eclare-sc[tutorials] @ git+https://github.com/li-lab-mcgill/ECLARE"   # or pip install -e ".[tutorials]" in a clone
# download the tutorial dataset (Zenodo, "ECLARE tutorial data"), unpack it, then
export ECLARE_TUTORIAL_DATA=/path/to/eclare_tutorial_data
jupyter lab tutorials/   # run 01, 02, 03 in order (02 and 03 reuse the models saved by 01 in tutorial_outputs/)
```

A GPU makes each notebook run in a few minutes; CPU works but is slower. The notebooks are generated from `src/*.py`
(`python tutorials/py2nb.py`) and executed with `python tutorials/run_tutorials.py`.

The tutorial dataset holds raw-count subsets (6,000 nuclei each) of three public paired multiome datasets of human prefrontal
cortex (DLPFC_Anderson GSE214637, DLPFC_Ma GSE207334, PFC_Zhu GSE204684) and a gene-coordinate table; it is built from the
manuscript's benchmark inputs by `reproducibility/make_tutorial_data.py`.
