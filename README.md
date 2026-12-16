# COSJ100018+022138: Large mass--light misalignment in an inclined disk lens at cosmic noon

This repository contains the analysis code, lens-modelling configurations, and summary results supporting the manuscript *"Large mass--light misalignment in an inclined disk lens at cosmic noon"*.

## Repository vs. Full Data Archive

- **GitHub (this repository, ~27 MB)**:
  - Post-processing and figure-reproduction notebooks: `calculate_quantities.ipynb` and `plots.ipynb`.
  - Manuscript and Extended Data figures (`figures/*.pdf`).
  - Best-run lens-modelling summaries (`composite.png`, `kwargs_result.json`, `kwargs_sigma.json`, `mass_light_overlay.png`, `modeling_result.fits`) for all five F277W models (`modelling_F277W_*/pixelated_hmc/`) and the seven propagated NIRCam bands (`modelling_F{090W..444W}_EPL_from_F277W/.../run_*/`).
  - `41 x 41` cutouts, noise maps, masks, and `STARRED` PSFs (`F090W_coadd_resampled/`–`F200W_coadd_resampled/`, `F277W_coadd/`–`F444W_coadd/`).
  - Pipeline scripts: `run_sw_006_direct_ps.py`, `sed_fitting/`, `TNG/code/`, and `TNG/catalog/`.
- **Zenodo / Google Drive (full data archive)**:
  - Full 12,000-draw HMC posterior chains (`hmc_samples.h5`, ~565–570 MB per F277W model), multi-run SVI/HMC directories, `coadds/` mosaics & coadd reduction scripts, `sed_fitting/` photometry/posterior CSVs, and `TNG/` catalogues/particle cutouts.
  - To reproduce all notebooks end-to-end, download the full data archive into this directory (preserving relative paths) and install or clone [`herculens_wrapper`](https://github.com/xczhou-astro/herculens_wrapper) alongside this repository (`../herculens_wrapper`).

## Reproducing Quantities and Figures

Run from the repository root (`results/`):

```bash
jupyter nbconvert --to notebook --execute --inplace calculate_quantities.ipynb
```

`plots.ipynb` automatically resolves `RESULTS_DIR` relative to the working directory and writes all generated figures to `./figures/`.

## Software Dependencies

- Python 3.11+ (`numpy`, `scipy`, `pandas`, `astropy`, `h5py`, `matplotlib`, `numba`, `jax`)
- [`Herculens`](https://github.com/Herculens/herculens) & [`herculens_wrapper`](https://github.com/xczhou-astro/herculens_wrapper)
- [`STARRED`](https://github.com/cosmograil/starred)
- [`BAGPIPES`](https://github.com/ACCarnall/bagpipes) & [`EAZY`](https://github.com/gbrammer/eazy-py)
