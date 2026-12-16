"""F277W SIE pipeline: parametric SVI -> pixelated SVI -> pixelated HMC.
This is for comparison with modelling by COWLS

Examples
--------
python SIE_modelling.py --stage pipeline
python SIE_modelling.py --stage pixelated_svi
python SIE_modelling.py --stage single --sampler svi --source-method parametric
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

# Prevent XLA CPU YNN/Slinky recursion stack overflow (Bus error: 10) on macOS ARM64
# _flags = os.environ.get("XLA_FLAGS", "")
# if "dot-library-rewriter" not in _flags:
#     os.environ["XLA_FLAGS"] = f"{_flags} --xla_disable_hlo_passes=dot-library-rewriter,ynn-fusion".strip()

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
DATA_DIR = Path("../F277W_coadd")
LOCAL_WRAPPER = SCRIPT_DIR.parents[1] / "herculens_wrapper"
if LOCAL_WRAPPER.is_dir() and str(LOCAL_WRAPPER) not in sys.path:
    sys.path.insert(0, str(LOCAL_WRAPPER))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F277W single-band SIE modelling.")
    parser.add_argument("--stage", choices=("pipeline", "parametric_svi", "pixelated_svi", "pixelated_hmc", "single"), default="pipeline")
    parser.add_argument("--sampler", choices=("svi", "hmc"), default=None)
    parser.add_argument("--source-method", choices=("parametric", "pixelated"), default=None)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES value; omitted leaves the environment unchanged.")
    parser.add_argument("--svi-runs", type=int, default=4)
    parser.add_argument("--svi-iterations", type=int, default=10_000)
    parser.add_argument("--pixelated-warmup", type=int, default=2_000)
    parser.add_argument("--hmc-warmup", type=int, default=2_000)
    parser.add_argument("--hmc-samples", type=int, default=6_000)
    parser.add_argument("--hmc-chains", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument("--disable-gibbs", action="store_true", default=False, help="Disable Gibbs-within-HMC and run joint NUTS.")
    parser.add_argument("--init-params-path", type=Path, default=None, help="Warm start for a single selected stage.")
    parser.add_argument("--pixelated-init-path", type=Path, default=None, help="Parametric-SVI warm start in pipeline mode.")
    parser.add_argument("--hmc-init-path", type=Path, default=None, help="Pixelated-SVI warm start in pipeline mode.")
    parser.add_argument("--residual-vis-max", type=float, default=3.0)
    parser.add_argument("--crop-size", type=int, default=41)
    parser.add_argument("--coadd-dir", type=Path, default=None, help="Path to coadd directory (defaults based on pixel scale)")
    parser.add_argument("--pixel-scale", type=float, default=0.06)
    parser.add_argument("--supersampling-factor", type=int, default=3)
    parser.add_argument("--source-grid-scale", type=float, default=1.0)
    parser.add_argument('--likelihood-scale', type=float, default=1.0)
    args = parser.parse_args()
    for name in ("svi_runs", "svi_iterations", "pixelated_warmup", "hmc_warmup", "hmc_samples", "hmc_chains", "checkpoint_interval"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if args.stage == "single" and (args.sampler is None or args.source_method is None):
        parser.error("--stage single requires both --sampler and --source-method.")
    return args


def make_data(args: argparse.Namespace):
    from herculens_wrapper.api import SingleBandData
    data_dir = DATA_DIR
    return SingleBandData.from_fits(
        data_dir / "Data_cutout.fits", 
        None,
        data_dir / "psf_modelled_oversample3.fits",
        pixel_scale=args.pixel_scale, crop_size=args.crop_size,
        source_arc_mask_path=str(data_dir / "mask_1.fits"),
        psf_supersampling_factor=3, 
        exposure_time=11199.78, 
        background_rms_prior=[0.003, 0.008],
    )


def make_profiles(source_method: str, pixel_scale: float, crop_size: int):
    from herculens_wrapper.api import LensProfileCollection, LightProfile, MassProfile
    lens_mass = MassProfile(["EPL", "MPPL", "MPPL", "SHEAR"], prior=[
        {"theta_E": [0.0, 0.6], "gamma": [2, 0.2, 1.2, 2.8],
        "center_x": [0.0, 0.1, -0.3, 0.3], "center_y": [0.0, 0.1, -0.3, 0.3], 
        #  "e1": [-0.5, 0.5], "e2": [-0.5, 0.5]},
         "q": [0.2, 1.0], "phi": [-90, 90]},
         {
            'm': 3,
            # 'e_x': [0.0, 0.007, -0.05, 0.05],
            # 'e_y': [0.0, 0.007, -0.05, 0.05],
            "e_x": [0.0, 0.008, -0.05, 0.05],
            "e_y": [0.0, 0.008, -0.05, 0.05],
            'gamma': ['correlated', 'lens_mass', 0, 'gamma'],
            'center_x': ['correlated', 'lens_mass', 0, 'center_x'],
            'center_y': ['correlated', 'lens_mass', 0, 'center_y'],
            'b': ['correlated', 'lens_mass', 0, 'theta_E'],
        },
        {
            'm': 4,
            # 'e_x': [0.0, 0.007, -0.05, 0.05],
            # 'e_y': [0.0, 0.007, -0.05, 0.05],
            "e_x": [0.0, 0.008, -0.03, 0.03],
            "e_y": [0.0, 0.008, -0.03, 0.03],
            'gamma': ['correlated', 'lens_mass', 0, 'gamma'],
            'center_x': ['correlated', 'lens_mass', 0, 'center_x'],
            'center_y': ['correlated', 'lens_mass', 0, 'center_y'],
            'b': ['correlated', 'lens_mass', 0, 'theta_E'],
        },
        {"ra_0": 0.0, "dec_0": 0.0, "gamma1": [-0.3, 0.3], "gamma2": [-0.3, 0.3]},
    ])
    n_gaussians = 10
    edges = 10 ** np.linspace(np.log10(pixel_scale * 0.5), np.log10(0.5 * pixel_scale * crop_size), n_gaussians + 1)
    lens_light = LightProfile(["GAUSSIAN_ELLIPSE"] * n_gaussians, prior=[
        {"amp": [2.0, 0.1], "sigma": [float(edges[i]), float(edges[i + 1])],
         "e1": [-0.5, 0.5], "e2": [-0.5, 0.5],
         "center_x": [0.0, 0.1, -0.2, 0.2], "center_y": [0.0, 0.1, -0.2, 0.2]}
        for i in range(n_gaussians)
    ])
    if source_method == "parametric":
        source_light = LightProfile("SERSIC_ELLIPSE", prior={
            "amp": [2.0, 0.1], "R_sersic": [0.2, 1.0], "n_sersic": [1.0, 8.0],
            "e1": [-0.5, 0.5], "e2": [-0.5, 0.5],
            "center_x": [0.0, 0.1, -0.3, 0.3], "center_y": [0.0, 0.1, -0.3, 0.3],
        })
    elif source_method == "pixelated":
        source_light = LightProfile("PIXELATED", prior={
            "pixel_grid": {"pixel_adaptive_grid": True, "pixel_grid_shape": 60,
                           "pixel_interpol": "fast_bilinear", "pixel_scale_factor": 0.5,
                           "grid_center": (0.0, 0.0), "grid_shape": (2.0, 2.0)},
            "pixelated_prior": {"prior_type": "matern", "regul_strengths": (3.0, 3.0),
                                 "k_zero": 0.0, "n_value_low": 1e-4, "n_value_high": 100.0,
                                 "sigma_low": 1e-5, "sigma_high": 10.0,
                                 "rho_low": None, "rho_high": None, "positive": False},
        })
    else:
        raise ValueError(f"Unsupported source method {source_method!r}.")
    return LensProfileCollection(lens_mass=lens_mass, lens_light=lens_light, source_light=source_light)


def make_model(args: argparse.Namespace, source_method: str):
    from herculens_wrapper.api import SingleBandModel
    return SingleBandModel(
        profiles=make_profiles(source_method, args.pixel_scale, args.crop_size), observation=make_data(args),
        numerics={"supersampling_factor": args.supersampling_factor, 'supersampling_convolution': True},
        source_grid_scale=args.source_grid_scale,
        likelihood_scale=args.likelihood_scale,
    )


def prepare_stage(model, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.data.show(scale="linear", save_path=directory / "input_data_linear.png")
    model.data.show(scale="log", save_path=directory / "input_data_log.png")
    model.data.save(directory / "data")
    if SCRIPT_PATH != (directory / SCRIPT_PATH.name).resolve():
        shutil.copy2(SCRIPT_PATH, directory / SCRIPT_PATH.name)


def run_svi(args: argparse.Namespace, source_method: str, directory: Path, init_path: Path | None) -> None:
    from herculens_wrapper.api import SingleBandResultsCombination, SamplerConfig
    model = make_model(args, source_method)
    prepare_stage(model, directory)
    results = []
    print(f"Starting {source_method} SVI with {args.svi_runs} runs: {directory}")
    for run_id in range(args.svi_runs):
        run_dir = directory / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        initial = model.initialize(
            seed=args.seed + run_id, run_id=run_id, init_params_path=init_path,
            pixelated_init_match="image",
            num_iterations_warmup=args.pixelated_warmup if source_method == "pixelated" else 0,
        )
        model.plot_initial_model(scale="linear", save_path=run_dir / "initial_guess_model.png", residual_vis_max=args.residual_vis_max)
        if source_method == "pixelated":
            model.plot_initial_source(scale="linear", save_path=run_dir / "initial_source_plane.png")
        sampler = SamplerConfig.svi(max_iterations=args.svi_iterations, learning_rate=1e-2, init_scale=0.01,
                                    loss_kind="trace_elbo", num_particles=10, random_seed=args.seed + run_id)
        result = model.run(sampler, init_params=initial)
        result.output(save_path=run_dir, residual_vis_max=args.residual_vis_max)
        results.append(result)
    SingleBandResultsCombination(results).output(directory, residual_vis_max=args.residual_vis_max)


def run_hmc(args: argparse.Namespace, directory: Path, init_path: Path) -> None:
    from herculens_wrapper.api import SamplerConfig
    if not init_path.exists():
        raise FileNotFoundError(f"Pixelated HMC needs pixelated-SVI output: {init_path}")
    model = make_model(args, "pixelated")
    prepare_stage(model, directory)
    initial = model.initialize(seed=args.seed, run_id=0, init_params_path=init_path,
                               pixelated_init_match="image", num_iterations_warmup=args.pixelated_warmup)
    model.plot_initial_model(scale="linear", save_path=directory / "initial_guess_model.png", residual_vis_max=args.residual_vis_max)
    model.plot_initial_source(scale="linear", save_path=directory / "initial_source_plane.png")
    sampler = SamplerConfig.hmc(num_warmup=args.hmc_warmup, num_samples=args.hmc_samples,
                                num_chains=args.hmc_chains, checkpoint_interval=args.checkpoint_interval,
                                disable_gibbs=args.disable_gibbs, init_max_retries=0, 
                                random_seed=args.seed)
    result = model.run(sampler, init_params=initial, save_path=directory)
    result.output(save_path=directory, residual_vis_max=args.residual_vis_max)


def requested_pair(args: argparse.Namespace) -> tuple[str, str]:
    canonical = {"parametric_svi": ("svi", "parametric"), "pixelated_svi": ("svi", "pixelated"), "pixelated_hmc": ("hmc", "pixelated")}
    if args.stage == "single":
        return args.sampler, args.source_method
    sampler, source = canonical[args.stage]
    if args.sampler not in (None, sampler) or args.source_method not in (None, source):
        raise ValueError(f"--stage {args.stage} requires --sampler {sampler} --source-method {source}.")
    return sampler, source


def main() -> None:
    args = parse_arguments()
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    root = args.output_root.expanduser().resolve()
    paths = {name: root / name for name in ("parametric_svi", "pixelated_svi", "pixelated_hmc")}
    if args.stage == "pipeline":
        if args.sampler is not None or args.source_method is not None or args.init_params_path is not None:
            raise ValueError("For pipeline warm starts use --pixelated-init-path and --hmc-init-path.")
        run_svi(args, "parametric", paths["parametric_svi"], None)
        run_svi(args, "pixelated", paths["pixelated_svi"], args.pixelated_init_path or paths["parametric_svi"])
        run_hmc(args, paths["pixelated_hmc"], args.hmc_init_path or paths["pixelated_svi"])
        return
    sampler, source = requested_pair(args)
    directory = paths.get(f"{source}_{sampler}", root / f"{source}_{sampler}")
    if sampler == "svi":
        init_path = args.init_params_path
        if source == "pixelated":
            init_path = init_path or paths["parametric_svi"]
            if not init_path.exists():
                raise FileNotFoundError(f"Pixelated SVI needs parametric-SVI output: {init_path}")
        run_svi(args, source, directory, init_path)
    else:
        run_hmc(args, directory, args.init_params_path or paths["pixelated_svi"])


if __name__ == "__main__":
    main()
