# Third-party baseline code

The benchmark harness runs three baselines from source. Their code is not copied into this repository: `install_third_party.sh`
clones each upstream repository at the commit used for the manuscript and applies a small patch.

| Method | Upstream | Commit | Patch (what it changes) |
|---|---|---|---|
| scJoint | https://github.com/SydneyBioX/scJoint | `cbbfa5d` | `patches/scjoint.patch`: dataset configurations (paths, input sizes, training settings) for the manuscript's datasets, CPU / GPU device selection, and edits to the data loaders, k-NN and training loops (9 files; the harness wrappers import its model and loss classes) |
| scDART | https://github.com/PeterZZQ/scDART | `b76bad6` | `patches/scdart.patch`: diffusion distances computed from a PHATE diffusion operator with torch on the GPU (`diffusion_dist.py`), and a matching edit in `scDART.py` |
| MOJITOO | https://github.com/CostaLab/MOJITOO | `1ee6af1` | `patches/mojitoo.patch`: dependency pins of the Python package `pymojitoo` (`setup.py`) |

Applying the patches to these commits reproduces, file for file, the copies used to run the benchmarks. Each upstream project keeps
its own licence.
