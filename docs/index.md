# ECLARE

ECLARE (**E**nsemble knowledge distillation for **C**ontrastive **L**earning of **A**TAC and **R**NA **E**mbeddings) integrates
single-nucleus RNA-seq and ATAC-seq measured in different nuclei. Contrastive teachers are trained on paired multiome datasets; a
student learns from their cross-modal similarities to embed the RNA and ATAC nuclei of an unpaired dataset in one space.

![ECLARE overview](images/eclare_overview.png)

* [Installation](installation.md)
* [Tutorials](tutorials/01_quickstart.ipynb): quickstart, student options, downstream analyses
* [API reference](api.md)
* [Reproducing the manuscript](reproducibility.md)

Preprint: Mann-Krzisnik D., Chawla A., Turecki G., Nagy C., Li Y. *bioRxiv* (2025), https://doi.org/10.1101/2025.01.24.634799
