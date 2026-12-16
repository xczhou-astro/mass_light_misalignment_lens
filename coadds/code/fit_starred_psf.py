#!/usr/bin/env python3
"""Reconstruct a shared empirical coadd PSF from vetted, unsaturated stars.

Run with the herculens environment (starred-astro 1.6). Catalogue coordinates
are zero-based coadd pixels. No interpolation is applied to the input stamps.
"""
import argparse
import copy
import csv
import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault('JAX_PLATFORM_NAME', 'cpu')
import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from starred.psf.psf import PSF
from starred.psf.loss import Loss
from starred.psf.parameters import ParametersPSF
from starred.optim.optimization import Optimizer
from starred.utils.noise_utils import propagate_noise


class WindowedPSF(PSF):
    """Limit empirical corrections to radii supported by these faint stars.

    The analytic Moffat wings remain outside 1 arcsec. A cosine transition
    avoids an unconstrained pixel-grid pedestal in the jointly masked corner.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        yy, xx = np.indices((self.image_size_up, self.image_size_up))
        radius = np.hypot(xx-(self.image_size_up-1)/2, yy-(self.image_size_up-1)/2)/self.upsampling_factor
        phase = np.clip((radius-10.)/6., 0., 1.)
        self.correction_window = jnp.asarray(.5*(1+np.cos(np.pi*phase)))

    def get_background(self, kwargs_background):
        return super().get_background(kwargs_background)*self.correction_window


def serial(value):
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    return np.asarray(value).tolist()


def prepare_stamps(path, catalogue, ids, size):
    rows = list(csv.DictReader(open(catalogue)))
    chosen = [next(r for r in rows if int(r['id']) == i) for i in ids]
    data, errors, masks, info = [], [], [], []
    with fits.open(path) as hdul:
        sci, err = hdul['SCI'].data, hdul['ERR'].data
        half = size // 2
        for star in chosen:
            x, y = float(star['x']), float(star['y'])
            ix, iy = int(round(x)), int(round(y))
            sy, sx = slice(iy-half, iy+half+1), slice(ix-half, ix+half+1)
            d, e = sci[sy, sx].astype(float), err[sy, sx].astype(float)
            if d.shape != (size, size):
                raise ValueError('Star stamp crosses image boundary')
            yy, xx = np.mgrid[iy-half:iy+half+1, ix-half:ix+half+1]
            mask = np.isfinite(d) & np.isfinite(e) & (e > 0)
            neighbours = []
            for other in rows:
                if other['id'] == star['id']:
                    continue
                ox, oy = float(other['x']), float(other['y'])
                radius = max(4., min(12., 1.7*float(other['fwhm_pix'])+2.))
                if abs(ox-ix) < half+radius and abs(oy-iy) < half+radius:
                    mask &= np.hypot(xx-ox, yy-oy) > radius
                    # An extended neighbour's halo reaches beyond its detection
                    # aperture. Exclude the side toward it, preserving the core.
                    distance = np.hypot(ox-x, oy-y)
                    if float(other['fwhm_pix']) > 3.5 and distance < size:
                        projection = ((xx-x)*(ox-x)+(yy-y)*(oy-y))/distance
                        edge = max(3., distance-(2.5*float(other['fwhm_pix'])+2.))
                        mask &= projection < edge
                    neighbours.append({'id': int(other['id']), 'radius_pix': radius})
            if not np.all(mask[np.hypot(xx-x, yy-y) < 2]):
                raise ValueError(f"Invalid/masked core of star {star['id']}")
            r = np.hypot(xx-x, yy-y)
            sky_pixels = mask & (r > 0.33*size) & (r < 0.47*size)
            sky, _, sky_std = sigma_clipped_stats(d[sky_pixels], sigma=3)
            flux = np.sum((d-sky)[mask & (r < 10)])
            if flux <= 0:
                raise ValueError('Nonpositive normalization flux')
            data.append(np.where(mask, (d-sky)/flux, 0.))
            errors.append(np.where(mask, e/flux, np.median(e[mask])/flux))
            masks.append(mask.astype(float))
            info.append(dict(star, stamp_center_xy=[ix, iy], sky=float(sky),
                             sky_std=float(sky_std), normalization_flux=float(flux),
                             neighbours=neighbours))
    return np.array(data), np.array(errors), np.array(masks), info


def write_kernel(path, kernel, scale, factor, nstars):
    kernel = np.array(kernel, dtype=float, copy=True)
    if not np.isfinite(kernel).all() or kernel.sum() <= 0:
        raise ValueError('Invalid PSF')
    kernel /= kernel.sum()
    header = fits.Header()
    header['BUNIT'] = '1'
    header['FILTER'] = 'F277W'
    header['PIXSCALE'] = (scale/factor, 'arcsec per pixel')
    header['PSFSUP'] = (factor, 'sampling relative to science image')
    header['NORM'] = ('SUM1', 'unit total flux')
    header['NSTAR'] = nstars
    header['PSFTYPE'] = ('FULL', 'STARRED full PSF, including target Gaussian')
    header['PSFCENTX'] = (kernel.shape[1]-1)/2
    header['PSFCENTY'] = (kernel.shape[0]-1)/2
    header['HISTORY'] = 'Empirical PSF from coadd; no spatial/color correction.'
    fits.writeto(path, kernel, header, overwrite=True)
    return kernel


def publish_lens_psf(psf_dir, lens_dir, size=41):
    """Validate full kernels, then publish consistent centered native/3x crops."""
    psf_dir, lens_dir = Path(psf_dir), Path(lens_dir)
    native = fits.getdata(psf_dir/'psf_full_native.fits')
    high = fits.getdata(psf_dir/'psf_full_supersampled.fits')
    n = len(native)
    if n < size or (n-size) % 2:
        raise ValueError('Output crop must fit and share the kernel center')
    integrated = high.reshape(n, 3, n, 3).sum(axis=(1, 3))
    np.testing.assert_allclose(integrated, native, rtol=1e-10, atol=1e-12)
    yy, xx = np.indices(native.shape)
    core_fraction = float(native[np.hypot(xx-(n-1)/2, yy-(n-1)/2) < 5].sum())
    if core_fraction < .5:
        raise ValueError('Unphysical F277W broad pedestal: <50% flux within 0.315 arcsec')
    if -np.minimum(high, 0).sum() > 1e-6:
        raise ValueError('Significant negative PSF flux')
    start = (n-size)//2
    crop = native[start:start+size, start:start+size]
    high_crop = high[3*start:3*(start+size), 3*start:3*(start+size)]
    retained = float(crop.sum())
    # Remove only floating point/optimizer positivity tolerance (validated above).
    high_crop = np.maximum(high_crop, 0)
    crop = high_crop.reshape(size, 3, size, 3).sum(axis=(1, 3))
    nstars = fits.getheader(psf_dir/'psf_full_native.fits')['NSTAR']
    write_kernel(lens_dir/'psf.fits', crop, .063, 1, nstars)
    write_kernel(lens_dir/'psf_supersampled.fits', high_crop, .063, 3, nstars)
    summary = json.loads((psf_dir/'fit_summary.json').read_text())
    record = dict(method='STARRED shared full empirical PSF', star_ids=summary['star_ids'],
                  native_file=str((lens_dir/'psf.fits').resolve()), native_shape=[size, size],
                  supersampled_file=str((lens_dir/'psf_supersampled.fits').resolve()),
                  supersampled_shape=[size*3, size*3], supersampling_factor=3,
                  native_pixel_scale_arcsec=.063, high_res_pixel_scale_arcsec=.021,
                  retained_flux_relative_to_61px=retained, fraction_within_5_native_pixels=core_fraction,
                  full_kernel_directory=str(psf_dir.resolve()),
                  sky_fixed_to_independent_annular_estimate=True,
                  positivity_cleanup_flux=float(-np.minimum(high, 0).sum()),
                  exposure_mix_matches_lens=False,
                  missing_lens_exposure_weight_fraction_approx=.0876,
                  status='Initial empirical PSF; limited by two stars and spatial/exposure differences')
    dataset_path = lens_dir/'dataset.json'
    dataset = json.loads(dataset_path.read_text())
    dataset['psf'] = record
    dataset['files']['psf.fits'] = record['native_file']
    dataset['files']['psf_supersampled.fits'] = record['supersampled_file']
    dataset_path.write_text(json.dumps(dataset, indent=2)+'\n')
    (psf_dir/'export_validation.json').write_text(json.dumps(record, indent=2)+'\n')
    return record


def diagnostics(out, data, noise, masks, model, info, native, high, histories):
    fig, axes = plt.subplots(len(data), 4, figsize=(13, 3.5*len(data)), squeeze=False)
    for i, row in enumerate(axes):
        for ax, arr, title in zip(row[:3], [data[i], model[i], (data[i]-model[i])/noise[i]],
                                  ['Data (sky subtracted)', 'STARRED model', 'Residual / sigma']):
            arr = np.ma.array(arr, mask=masks[i] == 0)
            if title.startswith('Residual'):
                im = ax.imshow(arr, origin='lower', cmap='RdBu_r', vmin=-5, vmax=5)
            else:
                im = ax.imshow(arr, origin='lower', cmap='inferno',
                               norm=LogNorm(vmin=max(float(data[i].max())*1e-4, 1e-7), vmax=data[i].max()))
            ax.set_title(f"Star {info[i]['id']}: {title}", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=.046)
        row[3].imshow(masks[i], origin='lower', vmin=0, vmax=1, cmap='gray')
        row[3].set_title('Fit mask (white = used)')
    fig.tight_layout()
    fig.savefig(out/'fit_diagnostics.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    center = len(native)//2
    axes[0].imshow(native[center-10:center+11, center-10:center+11], origin='lower', cmap='inferno', extent=(-10.5,10.5,-10.5,10.5))
    axes[0].set_title('Native PSF: central 21 x 21 pixels')
    axes[1].imshow(high, origin='lower', cmap='inferno', norm=LogNorm(vmin=high.max()*1e-5, vmax=high.max()))
    axes[1].set_title('Full PSF: 3x sampling (log)')
    yy, xx = np.indices(high.shape)
    rr = np.hypot(xx-(high.shape[1]-1)/2, yy-(high.shape[0]-1)/2)*.063/3
    radii = np.linspace(.01, 1.8, 180)
    axes[2].plot(radii, [high[rr < r].sum() for r in radii])
    axes[2].set(xlabel='Radius (arcsec)', ylabel='Enclosed flux fraction', ylim=(0, 1.03))
    for name, history in histories.items():
        axes[3].plot(history, label=name)
    axes[3].set(xlabel='Iteration (within stage)', ylabel='Objective', yscale='log')
    axes[3].legend()
    fig.tight_layout()
    fig.savefig(out/'psf_preview.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits', type=Path, default=Path('coadds/F277W/F277W_coadd.fits'))
    p.add_argument('--catalogue', type=Path, default=Path('psf/F277W/candidate_catalog.csv'))
    p.add_argument('--ids', type=int, nargs='+', default=[12, 18])
    p.add_argument('--size', type=int, default=61)
    p.add_argument('--factor', type=int, default=3)
    p.add_argument('--iterations', type=int, default=2000)
    p.add_argument('--out', type=Path, default=Path('psf/F277W'))
    p.add_argument('--publish', type=Path, help='Optional existing lens cutout directory for validated 41-pixel kernels')
    args = p.parse_args()
    if args.size % 2 != 1 or args.factor != 3:
        p.error('Use odd stamp size and factor=3 for this configuration')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data, noise, masks, info = prepare_stamps(args.fits, args.catalogue, args.ids, args.size)
    (out/'selected_stars.json').write_text(json.dumps(info, indent=2))
    with open(out/'selected_stars.csv', 'w') as f:
        keys = ['id', 'x', 'y', 'ra', 'dec', 'nexp', 'context', 'sky', 'normalization_flux']
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(info)
    fits.HDUList([fits.PrimaryHDU(data), fits.ImageHDU(noise, name='SIGMA'),
                  fits.ImageHDU(masks.astype('uint8'), name='MASK')]).writeto(out/'star_stamps.fits', overwrite=True)
    psf = WindowedPSF(image_size=args.size, number_of_sources=len(data), upsampling_factor=args.factor,
              gaussian_fwhm=2., elliptical_moffat=True)
    init, fixed, up, down = psf.smart_guess(data, masks=masks, fixed_background=True,
                                          guess_method='center', offset_limit=2., adjust_sky=False)
    # Intrinsic Moffat FWHM is in native pixels; allow a narrow core before
    # convolution with the target Gaussian (2 high-resolution pixels).
    for name in ['fwhm_x', 'fwhm_y']:
        down['kwargs_moffat'][name] = .5
    down['kwargs_moffat']['beta'] = 1.01
    param = ParametersPSF(init, fixed, kwargs_up=up, kwargs_down=down)
    loss = Loss(data, psf, param, noise**2, len(data), masks=masks)
    print('Analytic initialization', flush=True)
    opt = Optimizer(loss, param, method='l-bfgs-b')
    best, val, extra, runtime = opt.minimize(maxiter=2000, ftol=1e-10, maxls=40)
    kw = param.args2kwargs(best)
    print('Analytic:', float(val), str(extra['result_class'].message), runtime, flush=True)
    (out/'analytic_parameters.json').write_text(json.dumps(serial(kw), indent=2))
    histories = {'Analytic': np.asarray(opt.loss_history).tolist()}
    print('Propagating noise for wavelet regularization', flush=True)
    W = propagate_noise(psf, noise, kw, masks=masks, method='MC', num_samples=40,
                        seed=27, upsampling_factor=args.factor)[0]
    # Fix the analytic core and offsets during pixel reconstruction to remove
    # scale/centroid degeneracies. Fix sky at its independent annular estimate:
    # a free constant sky is degenerate with the pixel grid's unregularized
    # coarsest wavelet scale and creates a spurious PSF pedestal.
    fixed2 = copy.deepcopy(fixed)
    fixed2['kwargs_moffat'] = copy.deepcopy(kw['kwargs_moffat'])
    fixed2['kwargs_gaussian'] = {k: copy.deepcopy(kw['kwargs_gaussian'][k]) for k in ['x0', 'y0']}
    fixed2['kwargs_background'] = {'mean': np.zeros(len(data))}
    param2 = ParametersPSF(kw, fixed2, kwargs_up=up, kwargs_down=down)
    loss2 = Loss(data, psf, param2, noise**2, len(data), masks=masks, W=W,
                 regularize_full_psf=False, regularization_strength_scales=3.,
                 regularization_strength_hf=3., regularization_strength_positivity=1e5)
    print('Pixel reconstruction', flush=True)
    opt2 = Optimizer(loss2, param2, method='adabelief')
    best2, val2, extra2, runtime2 = opt2.minimize(max_iterations=args.iterations,
        min_iterations=args.iterations, init_learning_rate=1e-4, progress_bar=False,
        return_param_history=False, stop_at_loss_increase=False)
    kw2 = param2.args2kwargs(best2)
    histories['Pixel'] = np.asarray(opt2.loss_history).tolist()
    print('Pixel:', float(val2), runtime2, flush=True)
    # A bounded quasi-Newton finish resolves the small step size required by Adam.
    param3 = ParametersPSF(kw2, fixed2, kwargs_up=up, kwargs_down=down)
    loss3 = Loss(data, psf, param3, noise**2, len(data), masks=masks, W=W,
                 regularize_full_psf=False, regularization_strength_scales=3.,
                 regularization_strength_hf=3., regularization_strength_positivity=1e5)
    opt3 = Optimizer(loss3, param3, method='l-bfgs-b')
    best3, val3, extra3, runtime3 = opt3.minimize(maxiter=1600, ftol=1e-8, maxls=40, maxcor=10)
    kw3 = param3.args2kwargs(best3)
    histories['Refinement'] = np.asarray(opt3.loss_history).tolist()
    print('Refined:', float(val3), str(extra3['result_class'].message), runtime3, flush=True)
    (out/'fit_parameters.json').write_text(json.dumps(serial(kw3)))
    prediction = np.asarray(psf.model(**kw3))
    native = write_kernel(out/'psf_full_native.fits', psf.get_full_psf(**kw3, high_res=False), .063, 1, len(data))
    high = write_kernel(out/'psf_full_supersampled.fits', psf.get_full_psf(**kw3, high_res=True), .063, args.factor, len(data))
    chi2 = [float(np.mean(((data[i]-prediction[i])/noise[i])[masks[i] > 0]**2)) for i in range(len(data))]
    report = dict(input_fits=str(args.fits.resolve()), star_ids=args.ids, size=args.size,
                  supersampling=args.factor, pixel_scale_arcsec=.063,
                  full_psf=True, normalized_to_unit_sum=True, chi2_per_unmasked_pixel=chi2,
                  negative_flux_native=float(-np.minimum(native, 0).sum()),
                  negative_flux_supersampled=float(-np.minimum(high, 0).sum()),
                  analytic_objective=float(val), pixel_objective=float(val2), final_objective=float(val3),
                  refinement_success=bool(extra3['result_class'].success),
                  refinement_message=str(extra3['result_class'].message),
                  sky_fixed_to_independent_annular_estimate=True,
                  correction_taper_native_radii=[10, 16],
                  outer_wings_model='Analytic Moffat; empirical correction tapers to zero by 1.008 arcsec',
                  package_versions={k: version(k) for k in ['starred-astro', 'jax', 'astropy', 'numpy']},
                  mc_seed=27, mc_samples=40, lambda_starlet=3., lambda_positivity=1e5,
                  stars_exposure_context=252, lens_center_exposure_context=255,
                  limitations=['Morphological stellar candidates, not spectroscopically confirmed.',
                    'Stars have six exposures; lens center has eight. PSF may vary spatially and with source spectrum.',
                    'Diagonal pipeline errors used; drizzle pixel covariance is not modeled.',
                    'No PSF uncertainty marginalization; inspect star-by-star residuals before precision inference.'])
    (out/'fit_summary.json').write_text(json.dumps(report, indent=2))
    (out/'loss_history.json').write_text(json.dumps(histories))
    fits.HDUList([fits.PrimaryHDU(prediction), fits.ImageHDU((data-prediction)/noise, name='RESIDUAL_SIGMA')]).writeto(out/'star_models.fits', overwrite=True)
    diagnostics(out, data, noise, masks, prediction, info, native, high, histories)
    if args.publish:
        publish_lens_psf(out, args.publish)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
