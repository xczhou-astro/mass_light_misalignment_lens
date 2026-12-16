#!/usr/bin/env python3
"""
Direct two-step 0.06"/pix SW modelling using master_clumps_006_clean.json:
  1. parametric_svi_with_ps: 10-MGE lens_light + SERSIC_ELLIPSE source + point_sources
  2. pixelated_npix60_svi_with_ps: 10-MGE lens_light + 60x60 PIXELATED source + point_sources
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if "--gpus" in sys.argv:
    _idx = sys.argv.index("--gpus")
    if _idx + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_idx + 1]
else:
    for _arg in sys.argv[1:]:
        if _arg.startswith("--gpus="):
            os.environ["CUDA_VISIBLE_DEVICES"] = _arg.split("=", 1)[1]
            break

import numpy as np
from astropy.io import fits

PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_WRAPPER = PROJECT_DIR.parent / "herculens_wrapper"
if LOCAL_WRAPPER.is_dir() and str(LOCAL_WRAPPER) not in sys.path:
    sys.path.insert(0, str(LOCAL_WRAPPER))

F277W_HMC_PATH = PROJECT_DIR / "modelling_F277W_EPL" / "pixelated_hmc" / "kwargs_result.json"
MASTER_CLUMPS_006 = PROJECT_DIR / "clumps_catalog" / "master_clumps_006_clean.json"

BAND_CONFIG = {
    "F090W": {"coadd_dir": "F090W_coadd_resampled", "exposure_time": 4471.40, "background_rms_prior": [0.001, 0.03], "amp_prior": [1.0, 1.2]},
    "F115W": {"coadd_dir": "F115W_coadd_resampled", "exposure_time": 7071.52, "background_rms_prior": [0.001, 0.03], "amp_prior": [2.0, 0.1]},
    "F150W": {"coadd_dir": "F150W_coadd_resampled", "exposure_time": 9500.60, "background_rms_prior": [0.001, 0.03], "amp_prior": [1.0, 1.2]},
    "F200W": {"coadd_dir": "F200W_coadd_resampled", "exposure_time": 24088.68, "background_rms_prior": [0.001, 0.03], "amp_prior": [1.0, 1.2]},
}


def make_data(band: str, pixel_scale: float, crop_size: int, supersampling_factor: int):
    from herculens_wrapper.api import SingleBandData

    cfg = BAND_CONFIG[band]
    data_dir = PROJECT_DIR / cfg["coadd_dir"]
    return SingleBandData.from_fits(
        data_dir / "Data_cutout.fits",
        None,
        data_dir / "psf_modelled_oversample3.fits",
        pixel_scale=pixel_scale,
        crop_size=crop_size,
        psf_supersampling_factor=supersampling_factor,
        source_arc_mask_path=str(data_dir / "mask_1.fits"),
        exposure_time=cfg["exposure_time"],
        background_rms_prior=cfg["background_rms_prior"],
    )


def make_profiles(source_method: str, pixel_scale: float, crop_size: int, grid_shape: int, catalog: dict, positive: bool = False, amp_prior: list[float] | None = None):
    from herculens_wrapper.api import LensProfileCollection, LightProfile, MassProfile, PointSourceProfile

    with open(F277W_HMC_PATH) as f:
        kw_lens = json.load(f)["kwargs_lens"]
    epl_keys = ("theta_E", "gamma", "center_x", "center_y", "e1", "e2")
    shear_keys = ("ra_0", "dec_0", "gamma1", "gamma2")
    lens_mass = MassProfile(
        ["EPL", "SHEAR"],
        prior=[
            {k: float(kw_lens[0][k]) for k in epl_keys},
            {k: float(kw_lens[1][k]) for k in shear_keys},
        ],
    )

    n_gaussians = 10
    amp_prior = amp_prior or [1.0, 1.2]
    edges = 10 ** np.linspace(np.log10(pixel_scale * 0.5), np.log10(0.5 * pixel_scale * crop_size), n_gaussians + 1)
    lens_light = LightProfile(
        ["GAUSSIAN_ELLIPSE"] * n_gaussians,
        prior=[
            {
                "amp": list(amp_prior),
                "sigma": [float(edges[i]), float(edges[i + 1])],
                "e1": [-0.5, 0.5],
                "e2": [-0.5, 0.5],
                "center_x": [-0.03, 0.03],
                "center_y": [-0.03, 0.03],
            }
            for i in range(n_gaussians)
        ],
    )

    if source_method == "parametric":
        source_light = LightProfile(
            "SERSIC_ELLIPSE",
            prior={
                "amp": [1.0, 1.2],
                "R_sersic": [0.2, 1.0],
                "n_sersic": [1.0, 8.0],
                "e1": [-0.5, 0.5],
                "e2": [-0.5, 0.5],
                "center_x": [0.0, 0.1, -0.3, 0.3],
                "center_y": [0.0, 0.1, -0.3, 0.3],
            },
        )
    else:
        source_light = LightProfile(
            "PIXELATED",
            prior={
                "pixel_grid": {
                    "pixel_adaptive_grid": True,
                    "pixel_grid_shape": int(grid_shape),
                    "pixel_interpol": "fast_bilinear",
                    "pixel_scale_factor": 0.5,
                    "grid_center": (0.0, 0.0),
                    "grid_shape": (2.0, 2.0),
                },
                "pixelated_prior": {
                    "prior_type": "matern",
                    "regul_strengths": (3.0, 3.0),
                    "k_zero": 0.0,
                    "n_value_low": 1e-4,
                    "n_value_high": 100.0,
                    "sigma_low": 1e-5,
                    "sigma_high": 10.0,
                    "rho_low": 1.5,
                    "rho_high": None,
                    "positive": bool(positive),
                },
            },
        )

    sources = catalog.get("core_quads", []) + catalog.get("non_core_clumps", [])
    types, priors = [], []
    for src in sources:
        ra_list = [img["x"] for img in src["images"]]
        dec_list = [img["y"] for img in src["images"]]
        types.append("IMAGE_POSITIONS")
        priors.append({
            "ra": ra_list,
            "dec": dec_list,
            "n_images": len(ra_list),
            "sigma_image": 0.015,
            "pos_bound": 0.04,
            "amp": {"lognormal": src.get("amp_lognormal", [0.8, 0.8])},
        })
    point_sources = PointSourceProfile(types, prior=priors)

    return LensProfileCollection(
        lens_mass=lens_mass,
        lens_light=lens_light,
        source_light=source_light,
        point_source=point_sources,
    )


def measure_run(run_dir: Path, pixel_scale: float) -> tuple[float, float, dict]:
    conv = (pixel_scale / 206264.80624709636) ** 2 * 1e12
    with fits.open(run_dir / "modeling_result.fits") as h:
        ll = np.array(h["LENS_LIGHT"].data, dtype=float)
        mod = np.array(h["MEDIAN_MODEL"].data, dtype=float)
    ll_ujy = float(np.sum(ll) * conv)
    arc_ujy = float(np.sum(mod - ll) * conv)
    with open(run_dir / "metrics.json") as f:
        m = json.load(f)
    return ll_ujy, arc_ujy, m


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct two-step 0.06\"/pix SW modelling with clean point sources.")
    parser.add_argument("--band", required=True, choices=tuple(BAND_CONFIG.keys()))
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--svi-runs", type=int, default=4)
    parser.add_argument("--param-iters", type=int, default=10_000)
    parser.add_argument("--pix-iters", type=int, default=10_000)
    parser.add_argument("--grid-shape", type=int, default=60)
    parser.add_argument("--pixel-scale", type=float, default=0.06)
    parser.add_argument("--crop-size", type=int, default=41)
    parser.add_argument("--supersampling-factor", type=int, default=3)
    parser.add_argument("--source-grid-scale", type=float, default=0.8)
    parser.add_argument("--residual-vis-max", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--positive", action="store_true", default=False)
    parser.add_argument("--clumps-catalog", type=Path, default=MASTER_CLUMPS_006)
    parser.add_argument("--output-root", type=Path, default=None)
    cli = parser.parse_args()

    if cli.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cli.gpus

    from herculens_wrapper.api import SamplerConfig, SingleBandModel, SingleBandResultsCombination

    out_root = cli.output_root or (PROJECT_DIR / f"modelling_{cli.band}_EPL_from_F277W" / f"direct_ps_npix{cli.grid_shape}_clean")
    out_root.mkdir(parents=True, exist_ok=True)

    with open(cli.clumps_catalog) as f:
        catalog = json.load(f)

    # Step 1: parametric_svi_with_ps
    param_dir = out_root / "parametric_svi_with_ps"
    param_dir.mkdir(parents=True, exist_ok=True)
    amp_prior = BAND_CONFIG[cli.band]["amp_prior"]
    param_model = SingleBandModel(
        profiles=make_profiles("parametric", cli.pixel_scale, cli.crop_size, 60, catalog, positive=cli.positive, amp_prior=amp_prior),
        observation=make_data(cli.band, cli.pixel_scale, cli.crop_size, cli.supersampling_factor),
        numerics={"supersampling_factor": cli.supersampling_factor, "supersampling_convolution": True},
        source_grid_scale=cli.source_grid_scale,
    )
    param_model.data.show(scale="linear", save_path=param_dir / "input_data_linear.png")
    param_model.data.save(param_dir / "data")

    param_results = []
    for run_id in range(cli.svi_runs):
        run_dir = param_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        init1 = param_model.initialize(seed=cli.seed + run_id, run_id=run_id)
        res = param_model.run(
            SamplerConfig.svi(
                max_iterations=cli.param_iters,
                learning_rate=1e-2,
                init_scale=0.01,
                loss_kind="trace_elbo",
                num_particles=4,
                random_seed=cli.seed + run_id,
            ),
            init_params=init1,
        )
        res.output(save_path=run_dir, residual_vis_max=cli.residual_vis_max)
        param_results.append(res)
        ll_u, arc_u, m = measure_run(run_dir, cli.pixel_scale)
        print(f"[{cli.band} 0.06 Param+PS run_{run_id}] LL={ll_u:.4f} uJy, Arc={arc_u:.4f} uJy, logL={m['LOG_LIKELIHOOD_MEDIAN']:.2f}, chi2={m['CHI2_MEDIAN']:.2f}")

    SingleBandResultsCombination(param_results).output(param_dir, residual_vis_max=cli.residual_vis_max)
    with open(param_dir / "comparison.json") as f:
        comp = json.load(f)
    best_param = param_dir / max(comp.items(), key=lambda kv: kv[1]["metrics"]["LOG_LIKELIHOOD_MEDIAN"])[0]
    print(f"[{cli.band}] Best parametric_svi_with_ps: {best_param}")

    # Step 2: pixelated_npix60_svi_with_ps
    pix_dir = out_root / f"pixelated_npix{cli.grid_shape}_svi_with_ps"
    pix_dir.mkdir(parents=True, exist_ok=True)
    pix_model = SingleBandModel(
        profiles=make_profiles("pixelated", cli.pixel_scale, cli.crop_size, cli.grid_shape, catalog, positive=cli.positive, amp_prior=amp_prior),
        observation=make_data(cli.band, cli.pixel_scale, cli.crop_size, cli.supersampling_factor),
        numerics={"supersampling_factor": cli.supersampling_factor, "supersampling_convolution": True},
        source_grid_scale=cli.source_grid_scale,
    )
    pix_model.data.show(scale="linear", save_path=pix_dir / "input_data_linear.png")
    pix_model.data.save(pix_dir / "data")

    pix_results = []
    for run_id in range(cli.svi_runs):
        run_dir = pix_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        init2 = pix_model.initialize(
            seed=cli.seed + run_id,
            run_id=run_id,
            init_params_path=best_param,
            pixelated_init_match="image",
            num_iterations_warmup=2_000,
        )
        res = pix_model.run(
            SamplerConfig.svi(
                max_iterations=cli.pix_iters,
                learning_rate=1e-2,
                init_scale=0.01,
                loss_kind="trace_elbo",
                num_particles=4,
                random_seed=cli.seed + run_id,
            ),
            init_params=init2,
        )
        res.output(save_path=run_dir, residual_vis_max=cli.residual_vis_max)
        pix_results.append(res)
        ll_u, arc_u, m = measure_run(run_dir, cli.pixel_scale)
        print(f"[{cli.band} 0.06 Pix+PS run_{run_id}] LL={ll_u:.4f} uJy, Arc={arc_u:.4f} uJy, logL={m['LOG_LIKELIHOOD_MEDIAN']:.2f}, chi2={m['CHI2_MEDIAN']:.2f}, red_chi2={m['REDUCED_CHI2_MEDIAN']:.3f}")

    SingleBandResultsCombination(pix_results).output(pix_dir, residual_vis_max=cli.residual_vis_max)
    print(f"[{cli.band}] Done -> {pix_dir}")


if __name__ == "__main__":
    main()
