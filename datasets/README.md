# Dataset setup

The prepared CSV files in this directory are stored with **Git LFS** because some
are large. A normal Git checkout must have Git LFS installed to download the real
file contents.

From the repository root, run:

```bash
git lfs install
git lfs pull
git lfs ls-files
```

If you downloaded the repository using GitHub's **Download ZIP** button, the ZIP
may contain small Git LFS pointer files instead of the actual datasets. Clone the
repository with Git LFS installed, or install Git LFS and pull the objects.

The application checks for unresolved LFS pointers before loading the Module 1
training CSV and displays an actionable error rather than trying to parse the
pointer as dataset rows.

## Regenerating processed datasets

If the Git LFS objects are unavailable, regenerate the processed data by placing
the original corpora in `datasets/raw/` using the directory layout expected by
`src/dataset_pipeline.py`, then run the Module 1 dataset preparation workflow.
The raw PAN-PC-11, Webis-CPC-11, and MRPC corpora are not recreated from LFS pointer
files; obtain them from their respective official distribution sources and follow
their licences/terms.

Do not commit large raw corpora or private datasets directly to Git. Use Git LFS
for permitted large artifacts and keep provenance/licensing information with the
dataset.
