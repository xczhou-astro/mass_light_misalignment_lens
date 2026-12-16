#!/usr/bin/env python3
"""Analyze TNG subhalos: edge-on MGEs + face-on stars/gas, catalog rows.

Standalone file; numpy/scipy/h5py/matplotlib required, numba/threadpoolctl optional.
CLI: python tng_single_subhalo_mge.py 76537
Batch: python tng_single_subhalo_mge.py --input-catalog disk_ids.csv
Fast screening: add --fit-starts 1; default 3 keeps the three-start comparison.
Batch reruns resume from catalog.csv; --check-resume previews, --force refits.
Jupyter: %run tng_single_subhalo_mge.py 76537
Pipeline: from tng_single_subhalo_mge import analyze_subhalo, Settings

Single-ID/API defaults: snapshot 39, sims.TNG/TNG50-1/output, stellar J inside 2 stellar
half-mass radii defines edge-on. Projected aperture is a 20 physical kpc cylinder
through all bound subhalo particles. --orientation-radius 20 --aperture sphere
reproduces the earlier fixed-20-kpc orientation and spherical particle cut.

Stars are CURRENT STELLAR MASS as a light proxy, not band luminosity. Total mass
includes gas, DM, stars/winds and BH dynamical mass. Each independent 2D MGE has
10 positive Gaussians sharing its OWN q, PA and center. No geometry is shared
between the stellar and total groups. Delta PA is folded into [0,90] degrees.

Batch CLI reads the subhalo_id CSV column (optional snapshot column), preserving
order and removing duplicate IDs. Batch defaults: J within20 kpc, automatic
all-bound projected extent, 512 pixels, max_nfev600, no candidate q cut. Explicit
--radius selects a fixed aperture instead; --full-extent makes automatic scope
explicit. Single-ID CLI/API defaults above remain unchanged.

Exactly one ID per API call; no candidate discovery. Reader indices
and JIT compilation are reused in a Python pipeline. Particles stream in bounded
blocks, plots are closed automatically, and catalog writes flush+fsync per call.
Outputs are catalog.csv and optional flat PNGs; no JSON files are written.
API calls compute one ID; resume=True reuses a matching completed catalog row.
Full Gaussian parameters are returned only for newly computed measurements.
The figure has edge-on MGE overlays on the left and measured face-on stellar
surface density with gas mass contours on the right, for visual spiral checks.
For a memory-limited Jupyter pipeline, import analyze_subhalo_isolated: each
call uses one fresh child and waits for its exit, including native caches.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
import traceback
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares, nnls

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(**kwargs):
        return lambda function: function

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


@dataclass(frozen=True)
class Settings:
    snapshot: int = 39
    radius_kpc: float = 20.0
    orientation_radius_kpc: float = None  # None: 2 * catalog 3D stellar half-mass radius
    aperture: str = 'cylinder'            # full bound LOS; 'sphere' truncates the LOS
    pixels: int = 128
    chunk_particles: int = 100_000
    smoothing_kpc: float = 0.4
    ngauss: int = 10
    minimum_stars: int = 1000
    max_nfev: int = 400
    fit_starts: int = 3                   # 1: moment PA only; 3: also +45 and +90 deg
    pa_q_limit: float = 0.95              # nearly round models have unreliable PA
    maximum_fractional_l1: float = 0.35
    use_numba: bool = True
    blas_threads: int = 1

    def validate(self):
        for name in ('snapshot', 'pixels', 'chunk_particles', 'ngauss', 'minimum_stars', 'max_nfev', 'blas_threads', 'fit_starts'):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f'{name} must be an integer')
        if self.snapshot < 0 or not 32 <= self.pixels <= 512 or self.chunk_particles < 1:
            raise ValueError('Use snapshot >= 0, pixels in [32,512], and positive chunk size')
        if self.ngauss != 10 or self.minimum_stars < 3 or self.max_nfev < 1 or self.blas_threads < 1:
            raise ValueError('Use 10 Gaussians, minimum_stars >= 3, and positive solver/thread limits')
        if isinstance(self.fit_starts, bool) or self.fit_starts not in (1, 3):
            raise ValueError('fit_starts must be 1 or 3')
        if self.aperture not in ('sphere', 'cylinder'):
            raise ValueError('aperture must be sphere or cylinder')
        values = [self.radius_kpc, self.smoothing_kpc, self.pa_q_limit, self.maximum_fractional_l1]
        if not np.isfinite(values).all() or self.radius_kpc <= 0 or self.smoothing_kpc < 0:
            raise ValueError('Invalid physical map radius or smoothing')
        if not 0 < self.pa_q_limit <= 1 or self.maximum_fractional_l1 <= 0:
            raise ValueError('Invalid PA quality limits')
        if self.orientation_radius_kpc is not None and (
                not np.isfinite(self.orientation_radius_kpc) or self.orientation_radius_kpc <= 0):
            raise ValueError('orientation_radius_kpc must be positive or None')


# The numerical kernels/fit below preserve the conventions of tng_edgeon_mge.py.
# They are embedded here so this single file can be uploaded independently.

@njit(cache=False, nogil=True)
def _spin_chunk(r, m, star, v, radius2):
    # M, sum(m*r)[3], sum(m*v)[3], sum(m*r cross v)[3], angular scale, count.
    out = np.zeros(12)
    for i in range(len(m)):
        if not star[i] or r[i, 0]**2+r[i, 1]**2+r[i, 2]**2 >= radius2:
            continue
        j0 = r[i, 1]*v[i, 2] - r[i, 2]*v[i, 1]
        j1 = r[i, 2]*v[i, 0] - r[i, 0]*v[i, 2]
        j2 = r[i, 0]*v[i, 1] - r[i, 1]*v[i, 0]
        out[0] += m[i]
        for k in range(3):
            out[1+k] += m[i]*r[i, k]
            out[4+k] += m[i]*v[i, k]
        out[7] += m[i]*j0
        out[8] += m[i]*j1
        out[9] += m[i]*j2
        out[10] += m[i]*np.sqrt(j0*j0+j1*j1+j2*j2)
        out[11] += 1
    return out


@njit(cache=False, nogil=True)
def _deposit_chunk(r, m, star, basis, radius, sphere, has_stars, image, light):
    count = 0
    pixels = image.shape[0]
    scale = pixels/(2*radius)
    for i in range(len(m)):
        x = r[i, 0]*basis[0, 0]+r[i, 1]*basis[0, 1]+r[i, 2]*basis[0, 2]
        y = r[i, 0]*basis[1, 0]+r[i, 1]*basis[1, 1]+r[i, 2]*basis[1, 2]
        rad2 = r[i, 0]**2+r[i, 1]**2+r[i, 2]**2 if sphere else x*x+y*y
        if rad2 >= radius*radius:
            continue
        col, row = int(np.floor((x+radius)*scale)), int(np.floor((y+radius)*scale))
        if 0 <= col < pixels and 0 <= row < pixels:
            image[row, col] += m[i]
            if has_stars and star[i]:
                light[row, col] += m[i]
            count += 1
    return count


@njit(cache=False, nogil=True)
def _model_jacobian_numba(p, x, y, pixel_area, smoothing, ngauss=10):
    """Fuse all Gaussian values and analytic derivatives without large intermediates."""
    n = ngauss
    q, phi, cx, cy = p[2*n], p[2*n+1], p[2*n+2], p[2*n+3]
    c, s = np.cos(phi), np.sin(phi)
    sig2, A, B, amplitude = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for k in range(n):
        sig2[k] = np.exp(2*p[n+k])
        A[k] = sig2[k]+smoothing*smoothing
        B[k] = q*q*sig2[k]+smoothing*smoothing
        amplitude[k] = pixel_area*np.exp(p[k])/(2*np.pi*np.sqrt(A[k]*B[k]))
    model = np.zeros(len(x))
    jac = np.zeros((len(x), 2*n+4))
    for i in range(len(x)):
        dx, dy = x[i]-cx, y[i]-cy
        u, v = c*dx+s*dy, -s*dx+c*dy
        for k in range(n):
            ia, ib = 1/A[k], 1/B[k]
            G = amplitude[k]*np.exp(-.5*(u*u*ia+v*v*ib))
            model[i] += G
            jac[i, k] = G
            jac[i, n+k] = G*sig2[k]*(-ia-q*q*ib+u*u*ia*ia+q*q*v*v*ib*ib)
            jac[i, 2*n] += G*q*sig2[k]*(-ib+v*v*ib*ib)
            jac[i, 2*n+1] += G*u*v*(ib-ia)
            jac[i, 2*n+2] += G*(u*c*ia-v*s*ib)
            jac[i, 2*n+3] += G*(u*s*ia+v*c*ib)
    return model, jac


def warmup_numba(settings):
    """Compile once before timing individual galaxies; no notebook disk-cache dependency."""
    if not (settings.use_numba and NUMBA_AVAILABLE):
        return
    r, m, star = np.zeros((2, 3)), np.ones(2), np.ones(2, dtype=np.bool_)
    _spin_chunk(r, m, star, r.copy(), 1.)
    _deposit_chunk(r, m, star, np.eye(3), 1., True, True, np.zeros((4, 4)), np.zeros((4, 4)))
    p = np.r_[np.full(10, -np.log(10.)), np.zeros(10), .5, 0., 0., 0.]
    _model_jacobian_numba(p, np.zeros(2), np.zeros(2), 1., .4, 10)


def _ordered_files(directory, pattern):
    return sorted(directory.glob(pattern), key=lambda p: int(p.name.split(".")[-2]))


class TNGReader:
    """Read selected subhalos in bounded blocks, including blocks spanning files."""

    def __init__(self, base, snapshot, chunk_particles=100_000, offsets_path=None):
        self.snapshot = int(snapshot)
        self.base = Path(base)
        self.chunk_particles = int(chunk_particles)
        if self.chunk_particles < 1:
            raise ValueError('chunk_particles must be positive')
        tag = f"{snapshot:03d}"
        directory = self.base / f"snapdir_{tag}"
        self.snap_files = _ordered_files(directory, f"snap_{tag}.*.hdf5")
        if not self.snap_files:
            self.snap_files = _ordered_files(directory, f"snapshot_{tag}.*.hdf5")
        self.gc_files = _ordered_files(
            self.base / f"groups_{tag}", f"fof_subhalo_tab_{tag}.*.hdf5"
        )
        if not self.snap_files or not self.gc_files:
            raise FileNotFoundError(f"Missing snapshot/group catalog files under {self.base}")
        with h5py.File(self.snap_files[0], "r") as f:
            header = dict(f["Header"].attrs)
        self.a = float(header["Time"])
        self.h = float(header["HubbleParam"])
        self.box = float(header["BoxSize"])
        self.redshift = float(header["Redshift"])
        self.mass_table = np.asarray(header["MassTable"], dtype=float) * 1e10 / self.h
        expected = int(header["NumFilesPerSnapshot"])
        if len(self.snap_files) != expected:
            raise ValueError(f"Expected {expected} snapshot chunks; found {len(self.snap_files)}")
        if [int(p.name.split(".")[-2]) for p in self.snap_files] != list(range(expected)):
            raise ValueError("Snapshot file indices are not contiguous")
        counts = []
        for path in self.snap_files:
            with h5py.File(path, "r") as f:
                counts.append(np.asarray(f["Header"].attrs["NumPart_ThisFile"], dtype=np.int64))
        self.counts = np.asarray(counts)
        self.starts = np.vstack([np.zeros(6, dtype=np.int64), np.cumsum(self.counts, axis=0)])
        gc_counts = []
        for path in self.gc_files:
            with h5py.File(path, "r") as f:
                gc_counts.append(int(f["Header"].attrs["Nsubgroups_ThisFile"]))
                expected_gc = int(f['Header'].attrs.get('NumFiles', len(self.gc_files)))
        if [int(p.name.split('.')[-2]) for p in self.gc_files] != list(range(expected_gc)):
            raise ValueError('Group catalog chunks are incomplete or not contiguous')
        self.gc_starts = np.r_[0, np.cumsum(gc_counts, dtype=np.int64)]
        if offsets_path:
            self.offset_path = Path(offsets_path)
        else:
            candidates = [
                self.base.parent / "postprocessing" / "offsets" / f"offsets_{tag}.hdf5",
                self.base / "postprocessing" / "offsets" / f"offsets_{tag}.hdf5",
                self.base.parent / "offsets" / f"offsets_{tag}.hdf5",
                self.base / f"offsets_{tag}.hdf5",
                Path(f"/home/tnguser/sims.TNG/{self.base.parent.name}/postprocessing/offsets/offsets_{tag}.hdf5"),
            ]
            for cand in candidates:
                if cand.is_file():
                    self.offset_path = cand
                    break
            else:
                self.offset_path = candidates[0]
        if not self.offset_path.is_file():
            raise FileNotFoundError(f"Missing official particle offsets: {self.offset_path}")
        with h5py.File(self.offset_path, 'r') as f:
            if f['Subhalo/SnapByType'].shape != (int(self.gc_starts[-1]), 6):
                raise ValueError('Group catalog and official offset table have inconsistent shapes')

    def metadata(self, sid):
        sid = int(sid)
        if not 0 <= sid < self.gc_starts[-1]:
            raise ValueError(f"Invalid snapshot-local Subfind ID: {sid}")
        index = int(np.searchsorted(self.gc_starts, sid, side="right") - 1)
        with h5py.File(self.gc_files[index], "r") as f:
            row = sid - self.gc_starts[index]
            group = f["Subhalo"]
            center = np.asarray(group["SubhaloPos"][row], dtype=float)
            lengths = np.asarray(group["SubhaloLenType"][row], dtype=np.int64)
            flag = int(group["SubhaloFlag"][row]) if "SubhaloFlag" in group else None
            rhalf = float(group["SubhaloHalfmassRadType"][row, 4])*self.a/self.h if "SubhaloHalfmassRadType" in group else None
        with h5py.File(self.offset_path, "r") as f:
            offsets = np.asarray(f["Subhalo/SnapByType"][sid], dtype=np.int64)
        return dict(id=sid, center=center, lengths=lengths, offsets=offsets, flag=flag, rhalf_kpc=rhalf)

    def particles(self, meta, pt, velocities=False):
        cursor = int(meta["offsets"][pt])
        remaining = int(meta["lengths"][pt])
        if remaining and (cursor < 0 or cursor + remaining > self.starts[-1, pt]):
            raise ValueError(f"Invalid particle offsets for subhalo {meta['id']}, type {pt}")
        while remaining:
            index = int(np.searchsorted(self.starts[:, pt], cursor, side="right") - 1)
            local = cursor - int(self.starts[index, pt])
            size = min(remaining, self.chunk_particles, int(self.counts[index, pt]) - local)
            if size <= 0:
                raise ValueError("Invalid snapshot chunk boundary")
            section = slice(local, local + size)
            with h5py.File(self.snap_files[index], "r") as f:
                group = f[f"PartType{pt}"]
                r = np.asarray(group["Coordinates"][section], dtype=float)
                if "Masses" in group:
                    mass = np.asarray(group["Masses"][section], dtype=float) * 1e10 / self.h
                elif self.mass_table[pt] > 0:
                    mass = np.full(size, self.mass_table[pt])
                else:
                    raise ValueError(f"No particle masses for type {pt}")
                real_star = group["GFM_StellarFormationTime"][section] > 0 if pt == 4 else None
                v = np.asarray(group["Velocities"][section], dtype=float) * np.sqrt(self.a) if velocities else None
            r -= meta["center"]
            r -= self.box * np.rint(r / self.box)
            r *= self.a / self.h
            if not np.isfinite(r).all() or not np.isfinite(mass).all() or np.any(mass <= 0):
                raise ValueError("Nonfinite coordinates or nonpositive particle masses")
            if v is not None and not np.isfinite(v).all():
                raise ValueError("Nonfinite particle velocities")
            yield r, mass, real_star, v
            cursor += size
            remaining -= size
            del r, mass, real_star, v


def edgeon_basis(reader, meta, settings):
    """Image +y is stellar J; rows are image +x, image +y, LOS, in simulation xyz."""
    mass = 0.0
    mr, mv, mrv = np.zeros(3), np.zeros(3), np.zeros(3)
    nstar = 0
    angular_scale = 0.0
    for r, m, star, v in reader.particles(meta, 4, velocities=True):
        if settings.use_numba and NUMBA_AVAILABLE:
            stats = _spin_chunk(r, m, star, v, settings.orientation_radius_kpc**2)
            mass += stats[0]
            mr += stats[1:4]
            mv += stats[4:7]
            mrv += stats[7:10]
            angular_scale += stats[10]
            nstar += int(stats[11])
            continue
        use = star & (np.sum(r * r, axis=1) < settings.orientation_radius_kpc**2)
        r, m, v = r[use], m[use], v[use]
        mass += m.sum()
        mr += np.sum(m[:, None] * r, axis=0)
        mv += np.sum(m[:, None] * v, axis=0)
        ji = np.cross(r, v)
        mrv += np.sum(m[:, None] * ji, axis=0)
        angular_scale += np.sum(m * np.linalg.norm(ji, axis=1))
        nstar += len(m)
    if nstar < settings.minimum_stars or mass <= 0:
        raise ValueError(f"Only {nstar} true stars inside orientation aperture")
    bulk = mv / mass
    J = mrv - np.cross(mr, bulk)
    if np.linalg.norm(J) <= 1e-12 * max(angular_scale, np.finfo(float).tiny):
        raise ValueError("Stellar angular momentum cannot define a stable orientation")
    ey = J / np.linalg.norm(J)
    reference = np.eye(3)[np.argmin(np.abs(ey))]
    ex = np.cross(reference, ey)
    ex /= np.linalg.norm(ex)
    los = np.cross(ex, ey)
    return np.vstack([ex, ey, los]), bulk, nstar


def all_bound_extent(reader, meta, basis, settings):
    """Choose a covering radius without loading all particles into memory."""
    maximum, total_mass, stellar_mass = 0., 0., 0.
    counts = {}
    for pt in (0, 1, 4, 5):
        counts[pt] = 0
        for r, m, star, _ in reader.particles(meta, pt):
            if not len(m):
                continue
            positions = r if settings.aperture == 'sphere' else r @ basis[:2].T
            maximum = max(maximum, float(np.linalg.norm(positions, axis=1).max()))
            total_mass += float(m.sum())
            if pt == 4:
                stellar_mass += float(m[star].sum())
            counts[pt] += len(m)
    if sum(counts.values()) == 0 or not np.isfinite([maximum, total_mass, stellar_mass]).all():
        raise ValueError('Cannot determine a finite extent for the bound particles')
    radius = float(np.ceil((1.05*maximum+1.)/10.)*10.)
    return radius, dict(maximum_particle_radius_kpc=maximum,
                       radius_definition='3D' if settings.aperture == 'sphere' else 'projected',
                       fit_radius_kpc=radius, particle_counts=counts,
                       all_bound_mass_msun=total_mass, true_stellar_mass_msun=stellar_mass)


def project_maps(reader, meta, basis, settings, particle_types=(0, 1, 4, 5)):
    edges = np.linspace(-settings.radius_kpc, settings.radius_kpc, settings.pixels + 1)
    components = {}
    light = np.zeros((settings.pixels, settings.pixels))
    counts = {}
    for pt in particle_types:
        image = np.zeros_like(light)
        counts[pt] = 0
        for r, m, star, _ in reader.particles(meta, pt):
            if settings.use_numba and NUMBA_AVAILABLE:
                counts[pt] += _deposit_chunk(
                    r, m, star if star is not None else np.empty(0, dtype=np.bool_),
                    basis, settings.radius_kpc, settings.aperture == "sphere", pt == 4, image, light,
                )
                continue
            sky = r @ basis.T
            radius2 = np.sum(r * r, axis=1) if settings.aperture == "sphere" else np.sum(sky[:, :2]**2, axis=1)
            use = radius2 < settings.radius_kpc**2
            image += np.histogram2d(sky[use, 1], sky[use, 0], bins=(edges, edges), weights=m[use])[0]
            counts[pt] += int(use.sum())
            if pt == 4:
                use &= star
                light += np.histogram2d(sky[use, 1], sky[use, 0], bins=(edges, edges), weights=m[use])[0]
        components[pt] = image
    total = sum(components.values())
    return light, total, components, counts, edges


def project_faceon_maps(reader, meta, edgeon_basis_rows, settings):
    """Stellar-J LOS, with a right-handed (edge x, -edge LOS, stellar J) frame.

    Re-read ONLY type 0 and 4 in bounded blocks. Each camera applies the chosen
    sphere/cylinder aperture in its own image plane. Stars exclude type-4 wind
    cells; the gas map is PartType0 mass, without a temperature/SFR selection.
    These maps are solely for visual morphology checking, never for MGE fitting.
    """
    ex, jhat, los = np.asarray(edgeon_basis_rows)
    faceon_basis = np.vstack([ex, -los, jhat])
    stars, _, components, counts, _ = project_maps(
        reader, meta, faceon_basis, settings, particle_types=(0, 4))
    return stars, components[0], faceon_basis, counts


def _gaussians(x, y, logflux, logsigma, q, phi, cx, cy, smoothing):
    """Circularly convolved elliptical Gaussian density and analytic derivatives."""
    c, s = np.cos(phi), np.sin(phi)
    dx, dy = x - cx, y - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    sig2 = np.exp(2 * logsigma)
    A, B = sig2 + smoothing**2, q*q*sig2 + smoothing**2
    G = np.exp(logflux)[None, :] / (2*np.pi*np.sqrt(A*B))[None, :] * np.exp(
        -0.5 * (u[:, None]**2/A + v[:, None]**2/B)
    )
    return G, u, v, A, B, sig2, c, s


def model_and_jacobian(p, x, y, pixel_area, smoothing, ngauss=10):
    logflux, logsigma = p[:ngauss], p[ngauss:2*ngauss]
    q, phi, cx, cy = p[-4:]
    G, u, v, A, B, sig2, c, s = _gaussians(x, y, logflux, logsigma, q, phi, cx, cy, smoothing)
    G *= pixel_area  # normalized flux per pixel, evaluated at pixel centers
    du, dv = u[:, None], v[:, None]
    dsigma = G * (-sig2/A - q*q*sig2/B + sig2*du**2/A**2 + q*q*sig2*dv**2/B**2)
    dq = np.sum(G * (-q*sig2/B + q*sig2*dv**2/B**2), axis=1)
    dphi = np.sum(G * du*dv*(1/B - 1/A), axis=1)
    dcx = np.sum(G * (du*c/A - dv*s/B), axis=1)
    dcy = np.sum(G * (du*s/A + dv*c/B), axis=1)
    jac = np.column_stack([G, dsigma, dq, dphi, dcx, dcy])
    return G.sum(axis=1), jac


def evaluate_mge(fit, xx, yy, smoothing_kpc=0.0):
    """Render density only: never allocate a pixel-by-24 Jacobian for a plot."""
    phi = np.radians(fit['pa_deg'])
    c, s = np.cos(phi), np.sin(phi)
    dx, dy = xx-fit['center_kpc'][0], yy-fit['center_kpc'][1]
    u2, v2 = (c*dx+s*dy)**2, (-s*dx+c*dy)**2
    density = np.zeros_like(xx, dtype=float)
    q = fit['q']
    for flux, sigma in zip(fit['flux'], fit['sigma_major_kpc']):
        A, B = sigma**2+smoothing_kpc**2, q*q*sigma**2+smoothing_kpc**2
        density += flux/(2*np.pi*np.sqrt(A*B))*np.exp(-.5*(u2/A+v2/B))
    return density


def fit_mge(image, settings, progress=None, valid_mask=None):
    # The tall, narrow Jacobian often benefits from one BLAS thread in CPU-limited
    # cloud kernels. This context restores the user's thread settings afterward.
    context = threadpool_limits(limits=settings.blas_threads, user_api="blas") if threadpool_limits else nullcontext()
    with context:
        return _fit_mge(image, settings, progress, valid_mask)


def _fit_mge(image, settings, progress=None, valid_mask=None):
    settings.validate()
    n = settings.ngauss
    pixel = 2 * settings.radius_kpc / settings.pixels
    coords = (np.arange(settings.pixels) + 0.5) * pixel - settings.radius_kpc
    xx, yy = np.meshgrid(coords, coords)
    mask = xx**2 + yy**2 < settings.radius_kpc**2
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != image.shape:
            raise ValueError('valid_mask must match the image shape')
        mask &= valid_mask
        if mask.sum() < 4*n:
            raise ValueError('Too few observed pixels for the MGE fit')
    smoothed = gaussian_filter(image, settings.smoothing_kpc / pixel, mode="constant") if settings.smoothing_kpc else image.copy()
    norm = smoothed[mask].sum()
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Empty/nonfinite input map")
    data = smoothed[mask] / norm
    x, y = xx[mask], yy[mask]
    floor = max(float(np.percentile(data[data > 0], 90)) * 0.01, 1e-8)
    weight = 1 / np.sqrt(data + floor)  # heuristic density weighting, not calibrated noise
    cx, cy = np.sum(data*x), np.sum(data*y)
    dxy = np.column_stack([x-cx, y-cy])
    cov = (dxy.T * data) @ dxy
    eig, vectors = np.linalg.eigh(cov)
    eig = np.maximum(eig - settings.smoothing_kpc**2, pixel**2)
    q0 = np.clip(np.sqrt(eig[0]/eig[1]), 0.08, 0.98)
    phi0 = np.arctan2(vectors[1, -1], vectors[0, -1])
    bound_center = settings.radius_kpc / 4
    cx, cy = np.clip([cx, cy], -0.95*bound_center, 0.95*bound_center)
    sigmas = np.geomspace(pixel, settings.radius_kpc, n)
    lower = np.r_[np.full(n, -30.), np.full(n, np.log(pixel)), 0.05, -2*np.pi, -bound_center, -bound_center]
    upper = np.r_[np.full(n, np.log(1e4)), np.full(n, np.log(2*settings.radius_kpc)), 1., 2*np.pi, bound_center, bound_center]

    kernel = _model_jacobian_numba if settings.use_numba and NUMBA_AVAILABLE else model_and_jacobian
    cached_p, cached_residual, cached_jac = None, None, None
    kernel_evaluations = 0
    last_heartbeat = time.perf_counter()
    start_index = 0

    def evaluate(p):
        nonlocal cached_p, cached_residual, cached_jac, kernel_evaluations, last_heartbeat
        if cached_p is None or not np.array_equal(p, cached_p):
            value, derivative = kernel(p, x, y, pixel**2, settings.smoothing_kpc, n)
            cached_p = p.copy()
            cached_residual = (value-data)*weight
            derivative *= weight[:, None]
            cached_jac = derivative
            kernel_evaluations += 1
            if progress and time.perf_counter()-last_heartbeat >= 15.:
                progress(start=start_index, kernel_evaluations=kernel_evaluations)
                last_heartbeat = time.perf_counter()
        return cached_residual, cached_jac

    def residual(p):
        return evaluate(p)[0]

    def jacobian(p):
        return evaluate(p)[1]

    best = None
    shifts = (0.,) if settings.fit_starts == 1 else (0., np.pi/4, np.pi/2)
    for start_index, shift in enumerate(shifts, 1):
        if progress:
            progress(start=start_index, kernel_evaluations=kernel_evaluations)
        phi = (phi0 + shift + np.pi) % (2*np.pi) - np.pi
        p0 = np.r_[np.full(n, -np.log(n)), np.log(sigmas), q0, phi, cx, cy]
        G = kernel(p0, x, y, pixel**2, settings.smoothing_kpc, n)[1][:, :n] * n
        flux0, _ = nnls(G * weight[:, None], data * weight, maxiter=100*n)
        p0[:n] = np.log(np.maximum(flux0, 1e-4))
        fit = least_squares(residual, p0, jac=jacobian, bounds=(lower, upper),
                            max_nfev=settings.max_nfev, x_scale="jac",
                            ftol=1e-7, xtol=1e-7, gtol=1e-7)
        if best is None or fit.cost < best.cost:
            best = fit
    p = best.x
    order = np.argsort(p[n:2*n])
    flux = np.exp(p[:n])[order] * norm
    sigma = np.exp(p[n:2*n])[order]
    q, phi, cx, cy = p[-4:]
    angle = float(np.rad2deg(phi) % 180)
    e = (1-q)/(1+q)
    fit = dict(flux=flux, sigma_major_kpc=sigma, q=float(q), pa_deg=angle,
               center_kpc=np.array([cx, cy]), e1=float(e*np.cos(2*phi)), e2=float(e*np.sin(2*phi)),
               success=bool(best.success), message=best.message, nfev=int(best.nfev),
               cost=float(best.cost), n_effective=int(np.sum(flux > 1e-4*flux.sum())),
               kernel_evaluations=kernel_evaluations,
               fit_starts=settings.fit_starts,
               backend="numba" if settings.use_numba and NUMBA_AVAILABLE else "numpy")
    model = evaluate_mge(fit, xx, yy, settings.smoothing_kpc) * pixel**2
    fit["fractional_l1"] = float(np.abs(model[mask]-smoothed[mask]).sum()/norm)
    fit["input_aperture_mass"] = float(image.sum())
    fit["model_mass_within_fit_mask"] = float(model[mask].sum())
    fit["center_at_bound"] = bool(max(abs(cx), abs(cy)) > 0.99*bound_center)
    fit["q_at_lower_bound"] = bool(q < 0.0505)
    return fit, smoothed, model


def pa_difference(light, mass):
    """Acute angle between unoriented major axes, in [0, 90] degrees."""
    return float(abs((mass - light + 90.) % 180. - 90.))


def _fit_is_usable(fit, settings):
    return bool(fit["success"] and fit["q"] < settings.pa_q_limit
                and fit["fractional_l1"] <= settings.maximum_fractional_l1
                and not fit["center_at_bound"] and not fit["q_at_lower_bound"])


def _surface_density_background(image, settings):
    """Convert particle mass per pixel to the same smoothed physical Sigma used in fitting."""
    from scipy.ndimage import gaussian_filter
    pixel = 2*settings.radius_kpc/settings.pixels
    smoothed = gaussian_filter(image, settings.smoothing_kpc/pixel, mode="constant") if settings.smoothing_kpc else image.copy()
    return smoothed / pixel**2


def _log_contour_levels(log_density, mask, requested=None):
    finite = log_density[mask & np.isfinite(log_density)]
    if not len(finite):
        raise ValueError("The MGE has no positive finite surface density in the fitted aperture")
    lower, upper = float(finite.min()), float(finite.max())
    if requested is None:
        # The locations adapt to each model, but labels are actual log10 Sigma,
        # never peak-normalized fractions or particle counts.
        levels = upper + np.log10(np.array([.03, .3]))
    else:
        levels = np.unique(np.asarray(requested, dtype=float))
        if not np.isfinite(levels).all() or levels.ndim != 1:
            raise ValueError("Contour levels must be a finite sequence of log10 Sigma values")
    levels = levels[(levels > lower) & (levels < upper)]
    if requested is None and not len(levels) and upper > lower:
        levels = np.linspace(lower, upper, 4)[1:-1]
    if not len(levels):
        raise ValueError(f"No contour levels within model log10 Sigma range ({lower:.3g}, {upper:.3g})")
    return levels


def _draw_faceon_panel(fig, ax, stars, gas, settings, view, show_colorbar,
                       gas_log_levels=None):
    """Grayscale measured stellar Sigma and green measured gas iso-Sigma contours."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    radius = settings.radius_kpc
    ax.set_facecolor('black')
    ax.set(xlim=(-view, view), ylim=(-view, view), aspect='equal')
    ax.set_title('Face-on: stars + gas (LOS along stellar J)', color='white', fontsize=11)
    ax.set_xlabel('Face-on x [physical kpc]', color='white')
    ax.set_ylabel('Face-on y [physical kpc]', color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('white')
    if stars is None and gas is None:
        ax.text(.5, .5, 'Face-on maps not supplied', transform=ax.transAxes,
                ha='center', va='center', color='white')
        return dict(available=False)
    if stars is None or gas is None or stars.shape != (settings.pixels, settings.pixels) or gas.shape != stars.shape:
        raise ValueError('Supply both face-on mass maps with the configured pixel shape')
    stellar_sigma, gas_sigma = [_surface_density_background(image, settings) for image in (stars, gas)]
    coord = (np.arange(settings.pixels)+.5)*(2*radius/settings.pixels)-radius
    xx, yy = np.meshgrid(coord, coord)
    mask = xx**2+yy**2 < radius**2
    valid = stellar_sigma[mask & np.isfinite(stellar_sigma) & (stellar_sigma > 0)]
    limits = None
    if len(valid):
        vmax = float(valid.max())
        vmin = min(max(float(np.percentile(valid, 5)), vmax*1e-4), .9*vmax)
        limits = [vmin, vmax]
        image = ax.imshow(np.ma.masked_where(~mask | ~np.isfinite(stellar_sigma) | (stellar_sigma <= 0), stellar_sigma),
                          origin='lower', extent=[-radius, radius, -radius, radius],
                          cmap=plt.get_cmap('gray').with_extremes(bad='black'),
                          norm=LogNorm(vmin=vmin, vmax=vmax), interpolation='nearest')
        if show_colorbar:
            colorbar = fig.colorbar(image, ax=ax, fraction=.045, pad=.025, shrink=.85)
            colorbar.set_label(r'Face-on $\Sigma_\star$ [$M_\odot\,\mathrm{kpc}^{-2}$]', color='white')
            colorbar.ax.tick_params(colors='white')
            colorbar.outline.set_edgecolor('white')
    else:
        ax.text(.03, .78, 'No true stars in the face-on aperture', transform=ax.transAxes, color='white')
    valid_gas = gas_sigma[mask & np.isfinite(gas_sigma) & (gas_sigma > 0)]
    levels = np.empty(0)
    if len(valid_gas):
        logs = np.log10(np.maximum(gas_sigma, np.finfo(float).tiny))
        requested = gas_log_levels if gas_log_levels is not None else (
            float(np.log10(valid_gas.max()))+np.log10([.03, .1, .3]))
        lower, upper = float(logs[mask].min()), float(logs[mask].max())
        values = np.asarray(requested, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError('faceon_gas_log_levels must be finite physical log10 Sigma values')
        levels = np.unique(values[(values > lower) & (values < upper)])
        if len(levels):
            contours = ax.contour(xx, yy, np.ma.array(logs, mask=~mask), levels=levels,
                                  colors=['#39FF88'], linewidths=1.1)
            ax.clabel(contours, fmt=lambda value: f'{value:.1f}', inline=True,
                      inline_spacing=4, fontsize=8, colors=['#39FF88'])
        else:
            ax.text(.03, .78, 'Gas present; no contour levels in density range',
                    transform=ax.transAxes, color='#39FF88')
    else:
        ax.text(.03, .78, 'No bound gas in the face-on aperture', transform=ax.transAxes, color='#39FF88')
    ax.text(.02, .98,
            'Stars: measured mass surface density (grayscale)\n'
            'Gas: measured PartType0 mass contours (green)\n'
            + r'Gas labels: $\log_{10}[\Sigma_{\rm gas}/(M_\odot\,\mathrm{kpc}^{-2})]$',
            transform=ax.transAxes, va='top', fontsize=9, color='white',
            bbox=dict(facecolor='black', edgecolor='none', alpha=.7))
    ax.legend(handles=[Patch(facecolor='gray', label='Stars'),
                       Line2D([], [], color='#39FF88', label='Gas (all bound PartType0)')],
              loc='lower left', facecolor='black', edgecolor='gray', labelcolor='white', fontsize=9)
    return dict(available=True, stellar_background_limits_msun_kpc2=limits,
                gas_log10_sigma_levels=levels.tolist(), gas_present=bool(len(valid_gas)),
                gas_definition='All bound PartType0 mass; no temperature or SFR cut',
                stellar_definition='True-star mass; wind cells excluded',
                source='Measured particle/cell maps, not MGE models',
                visual_check_only=True, smoothing_kpc=settings.smoothing_kpc,
                surface_density_units='Msun/kpc^2')


def plot_surface_density_overlay(light_map, mass_map, light_fit, mass_fit, settings,
                                 subhalo_id, catalog_row=None, background="stellar",
                                 view_radius_kpc=None, stellar_log_levels=None,
                                 total_log_levels=None, surface_density_limits=None,
                                 show_colorbar=True, faceon_stars=None, faceon_gas=None,
                                 faceon_gas_log_levels=None):
    """Left: edge-on Sigma/MGE contours. Right: measured face-on stars and gas.

    Maps are input particle masses per pixel. Background and analytic contours
    use physical Msun/kpc^2 with the saved circular smoothing applied. A larger
    viewport does not extrapolate either the data or contours beyond the fitted
    aperture, and it does not change the fit.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    if background not in ("stellar", "total"):
        raise ValueError("background must be stellar or total")
    radius = settings.radius_kpc
    view = radius if view_radius_kpc is None else float(view_radius_kpc)
    if not np.isfinite(view) or view <= 0:
        raise ValueError("view_radius_kpc must be finite and positive")
    sigma = _surface_density_background(light_map if background == "stellar" else mass_map, settings)
    map_coord = (np.arange(settings.pixels)+.5)*(2*radius/settings.pixels)-radius
    map_x, map_y = np.meshgrid(map_coord, map_coord)
    map_mask = map_x**2+map_y**2 < radius**2
    valid = sigma[map_mask & np.isfinite(sigma) & (sigma > 0)]
    if not len(valid):
        raise ValueError("No positive surface density for the image background")
    if surface_density_limits is None:
        vmax = float(valid.max())
        vmin = min(max(float(np.percentile(valid, 5)), vmax*1e-4), vmax*.9)
    else:
        vmin, vmax = map(float, surface_density_limits)
    if not np.isfinite([vmin, vmax]).all() or not 0 < vmin < vmax:
        raise ValueError("surface_density_limits must be positive increasing Msun/kpc^2 values")

    plot_pixels = max(256, settings.pixels)
    coord = (np.arange(plot_pixels)+.5)*(2*radius/plot_pixels)-radius
    xx, yy = np.meshgrid(coord, coord)
    mask = xx**2+yy**2 < radius**2
    models = [evaluate_mge(fit, xx, yy, settings.smoothing_kpc) for fit in (light_fit, mass_fit)]
    logs = [np.log10(np.maximum(model, np.finfo(float).tiny)) for model in models]
    levels = [_log_contour_levels(logs[0], mask, stellar_log_levels),
              _log_contour_levels(logs[1], mask, total_log_levels)]
    colors = ["#FF6600", "#00DDE5"]
    cmap = plt.get_cmap("inferno").with_extremes(bad="black")
    fig, axes = plt.subplots(1, 2, figsize=(19, 9.5), constrained_layout=True, facecolor="black")
    ax, faceax = axes
    try:
        ax.set_title('Edge-on: stellar + total-mass MGE', color='white', fontsize=11)
        ax.set_facecolor("black")
        image = ax.imshow(np.ma.masked_where(~map_mask | ~np.isfinite(sigma) | (sigma <= 0), sigma),
                          origin="lower", extent=[-radius, radius, -radius, radius],
                          cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest")
        for log_density, values, color in zip(logs, levels, colors):
            contours = ax.contour(xx, yy, np.ma.array(log_density, mask=~mask),
                                  levels=values, colors=[color], linewidths=1.8)
            ax.clabel(contours, fmt=lambda value: f"{value:.1f}", inline=True,
                      inline_spacing=6, fontsize=11, colors=[color])
        # Major-axis guides use each group's fitted center and PA.
        for fitted, color, label in zip((light_fit, mass_fit), colors, ("Stellar MGE", "Total MGE")):
            angle = np.radians(fitted["pa_deg"])
            direction = .55*radius*np.array([np.cos(angle), np.sin(angle)])
            center = np.asarray(fitted["center_kpc"])
            ax.plot([center[0]-direction[0], center[0]+direction[0]],
                    [center[1]-direction[1], center[1]+direction[1]],
                    color=color, linestyle="--", linewidth=1., alpha=.8, label=label+" PA")
            ax.plot(*center, marker="+", color=color, markersize=8)
        ax.legend(loc="lower left", facecolor="black", edgecolor="gray", labelcolor="white", fontsize=9)
        ax.set(xlim=(-view, view), ylim=(-view, view), aspect="equal")
        ax.set_xlabel("Edge-on x [physical kpc]", color="white")
        ax.set_ylabel("Stellar J direction [physical kpc]", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("white")
        delta = pa_difference(light_fit["pa_deg"], mass_fit["pa_deg"])
        usable = _fit_is_usable(light_fit, settings) and _fit_is_usable(mass_fit, settings)
        comparison = ""
        if catalog_row is not None:
            try:
                previous = float(catalog_row["delta_pa_raw_deg"])
                if np.isfinite(previous):
                    comparison = f"; CSV delta PA={previous:.2f} deg"
            except (KeyError, TypeError, ValueError):
                pass
        fig.suptitle(
            f"Joint surface-density MGE overlays - Subhalo {subhalo_id}\n"
            f"Stellar MGE (orange): q={light_fit['q']:.2f}, PA={light_fit['pa_deg']:.1f} deg; "
            f"Total MGE (cyan): q={mass_fit['q']:.2f}, PA={mass_fit['pa_deg']:.1f} deg\n"
            f"Delta PA={delta:.2f} deg{comparison}; usable={usable}; fit radius={radius:g} physical kpc",
            fontsize=11, color="white")
        ax.text(.02, .98,
                "Stars: mass-weighted light proxy (not band luminosity)\nBackground: " + ("stellar" if background == "stellar" else "total") + " surface density\n"
                + r"Contour labels: $\log_{10}[\Sigma/(M_\odot\,\mathrm{kpc}^{-2})]$",
                transform=ax.transAxes, va="top", color="white", fontsize=9,
                bbox=dict(facecolor="black", edgecolor="none", alpha=.65))
        # A physical scale bar, in the same coordinates as the surface-density maps.
        target = view/2
        base = 10**np.floor(np.log10(target))
        candidates = base*np.array([1., 2., 5., 10.])
        bar = float(candidates[candidates <= target][-1])
        end, height = .9*view, -.87*view
        ax.plot([end-bar, end], [height, height], color="white", lw=4, solid_capstyle="butt")
        ax.text(end-bar/2, height-.035*view, f"{bar:g} kpc", ha="center", va="top", color="white")
        if show_colorbar:
            colorbar = fig.colorbar(image, ax=ax, fraction=.045, pad=.025, shrink=.85)
            colorbar.set_label(
                (r"$\Sigma_\star$" if background == "stellar" else r"$\Sigma_{\rm total}$")
                + r" [$M_\odot\,\mathrm{kpc}^{-2}$]", color="white")
            colorbar.ax.tick_params(colors="white")
            colorbar.outline.set_edgecolor("white")
        plot_info = dict(background=background, surface_density_units="Msun/kpc^2",
                         background_limits_msun_kpc2=[vmin, vmax],
                         stellar_log10_sigma_levels=levels[0].tolist(),
                         total_log10_sigma_levels=levels[1].tolist(),
                         view_radius_kpc=view, fit_radius_kpc=radius,
                         contours_limited_to_fit_aperture=True, scale_bar_kpc=bar)
        plot_info['layout'] = 'edgeon_mge_left_faceon_stars_gas_right'
        plot_info['faceon'] = _draw_faceon_panel(fig, faceax, faceon_stars, faceon_gas,
                                               settings, view, show_colorbar, faceon_gas_log_levels)
        return fig, plot_info
    except BaseException:
        plt.close(fig)
        raise


CATALOG_FIELDS = [
    'subhalo_id', 'snapshot', 'attempt_id', 'run_fingerprint', 'status', 'stage',
    'started_at_utc', 'finished_at_utc', 'elapsed_s', 'redshift', 'light_definition',
    'aperture', 'radius_kpc', 'rhalf_kpc', 'orientation_method', 'orientation_radius_kpc',
    'orientation_nstar', 'azimuth_deg', 'pixels', 'smoothing_kpc', 'ngauss_per_group',
    'pa_light_deg', 'pa_mass_deg', 'q_light', 'q_mass',
    'center_light_x_kpc', 'center_light_y_kpc', 'center_mass_x_kpc', 'center_mass_y_kpc',
    'delta_pa_raw_deg', 'delta_pa_deg', 'angle_usable', 'q_max', 'q_cut_pass', 'selected',
    'success_light', 'success_mass', 'fractional_l1_light', 'fractional_l1_mass',
    'center_at_bound_light', 'center_at_bound_mass', 'q_at_lower_bound_light', 'q_at_lower_bound_mass',
    'n_effective_light', 'n_effective_mass', 'backend',
    'stellar_mass_in_aperture_msun', 'total_mass_in_aperture_msun',
    'gas_mass_in_aperture_msun', 'dm_mass_in_aperture_msun',
    'stars_and_winds_mass_in_aperture_msun', 'bh_dynamical_mass_in_aperture_msun',
    'los_x', 'los_y', 'los_z', 'jhat_x', 'jhat_y', 'jhat_z',
    'figure_path', 'parameters_path', 'error',
]


def _clean_json(value):
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _run_context(base, settings, output_dir, catalog_path, offsets_path, azimuth_deg, q_max,
                 full_extent=False):
    settings.validate()
    if not np.isfinite(azimuth_deg):
        raise ValueError('azimuth_deg must be finite')
    if q_max is not None and (not np.isfinite(q_max) or not 0 < q_max <= 1):
        raise ValueError('q_max must be in (0,1] or None')
    base = str(Path(base).resolve())
    offsets = str(Path(offsets_path).resolve()) if offsets_path else None
    output = Path(output_dir or f'edgeon_single_snap{settings.snapshot:03d}').resolve()
    catalog = Path(catalog_path).resolve() if catalog_path else output/'catalog.csv'
    scientific = {key: value for key, value in asdict(settings).items()
                  if key not in ('use_numba', 'chunk_particles', 'blas_threads', 'fit_starts')}
    identity = dict(base=base, settings=scientific, azimuth_deg=float(azimuth_deg % 360),
                    offsets_path=offsets, q_max=q_max)
    if full_extent:
        identity['full_extent'] = True
    # Keep the scientific fingerprint stable across IO/doc edits; version estimator changes.
    fingerprint = ('v3-auto-' if full_extent else 'v2-')+hashlib.sha256(json.dumps(dict(identity, estimator_version=1),
                                                sort_keys=True).encode()).hexdigest()[:20]
    if settings.fit_starts == 1:
        fingerprint += '-s1'
    configuration = dict(identity, estimator_version=1, fit_starts=settings.fit_starts,
                         script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return dict(base=base, offsets_path=offsets, output=output, catalog=catalog,
                fingerprint=fingerprint, configuration=configuration)


def read_latest_catalog(path):
    """Index latest complete CSV lines; ignore an unterminated final fragment."""
    import fcntl
    try:
        handle = Path(path).open('rb')
    except FileNotFoundError:
        return {}
    latest = {}
    with handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        header = handle.readline()
        if not header:
            return latest
        if not header.endswith(b'\n') or next(csv.reader([header.decode('utf-8').rstrip()])) != CATALOG_FIELDS:
            raise ValueError(f'Catalog schema differs: {path}; use a new catalog filename')
        for line in handle:
            if not line.endswith(b'\n'):
                break
            values = next(csv.reader([line.decode('utf-8')], strict=True))
            if len(values) != len(CATALOG_FIELDS):
                raise ValueError(f'Malformed complete row in catalog: {path}')
            row = dict(zip(CATALOG_FIELDS, values))
            latest[(int(row['snapshot']), int(row['subhalo_id']))] = row
    return latest


def _resume_reason(sid, context, settings, full_extent, latest):
    row = latest.get((settings.snapshot, int(sid)))
    if row is None:
        return 'no_saved_measurement'
    if row['status'] not in ('ok', 'review') or row['stage'] != 'complete':
        return f'previous_status={row["status"]},stage={row["stage"]}'
    expected = {context['fingerprint']}
    if full_extent:
        try:
            resolved = replace(settings, radius_kpc=float(row['radius_kpc']))
            resolved.validate()
        except (TypeError, ValueError):
            return 'invalid_saved_radius'
        # Historical v2 CSVs stored the resolved radius, but not automatic scope.
        for automatic in (True, False):
            match = _run_context(context['base'], resolved, context['output'], context['catalog'],
                                 context['offsets_path'], context['configuration']['azimuth_deg'],
                                 context['configuration']['q_max'], full_extent=automatic)
            expected.add(match['fingerprint'])
    if settings.fit_starts == 1:
        # A three-start search includes the same first start: reuse completed
        # three-start results when screening, but refine single-start rows when
        # the user switches back to three starts.
        expected.update(value[:-3] for value in tuple(expected) if value.endswith('-s1'))
    if row['run_fingerprint'] not in expected:
        return 'settings_or_simulation_mismatch'
    return None


def _resume_record(sid, context, settings, full_extent, latest):
    if _resume_reason(sid, context, settings, full_extent, latest) is not None:
        return None
    row = latest[(settings.snapshot, int(sid))]
    text_fields = {'attempt_id', 'run_fingerprint', 'status', 'stage', 'started_at_utc',
                   'finished_at_utc', 'light_definition', 'aperture', 'orientation_method',
                   'backend', 'figure_path', 'parameters_path', 'error'}
    integer_fields = {'subhalo_id', 'snapshot', 'orientation_nstar', 'pixels', 'ngauss_per_group'}
    result = {}
    for key, value in row.items():
        if key in text_fields:
            result[key] = value or None
        elif not value:
            result[key] = None
        elif value in ('True', 'False'):
            result[key] = value == 'True'
        else:
            result[key] = int(value) if key in integer_fields else float(value)
    result.update(resumed=True, catalog_path=str(context['catalog']),
                  fit_starts=1 if row['run_fingerprint'].endswith('-s1') else 3)
    return result


def append_catalog(path, row):
    """Append one durable row under a process lock. Earlier rows are never rewritten.

    The only automatic repair is an unterminated final line left by a killed
    writer. Foreign schemas are rejected; earlier complete rows are preserved.
    """
    import fcntl  # Linux (TNG JupyterLab) and macOS
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        header = lock.readline()
        if header and (not header.endswith(b'\n') or next(csv.reader([header.decode('utf-8').rstrip()])) != CATALOG_FIELDS):
            raise ValueError(f'Catalog schema differs: {path}; use a new catalog filename')
        lock.seek(0, 2)
        end = lock.tell()
        if end:
            lock.seek(end-1)
            if lock.read(1) != b'\n':
                # Locate the final complete newline without loading the catalog.
                position = end
                while position:
                    start = max(0, position-8192)
                    lock.seek(start)
                    block = lock.read(position-start)
                    found = block.rfind(b'\n')
                    if found >= 0:
                        lock.truncate(start+found+1)
                        break
                    position = start
                print('Recovered an incomplete final catalog line; earlier rows preserved.', flush=True)
        with path.open('a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=CATALOG_FIELDS, restval='')
            if not header:
                writer.writeheader()
            values = {key: _clean_json(row.get(key)) for key in CATALOG_FIELDS}
            # Prevent embedded newlines in this append-only, one-line-per-attempt format.
            values = {key: ' '.join(value.splitlines()) if isinstance(value, str) else value
                      for key, value in values.items()}
            writer.writerow(values)
            handle.flush()
            os.fsync(handle.fileno())


@lru_cache(maxsize=1)
def get_reader(base='sims.TNG/TNG50-1/output', snapshot=39, chunk_particles=100_000, offsets_path=None):
    """Reuse only paths/headers across calls; no open handles or particle cache."""
    return TNGReader(base, snapshot, chunk_particles, offsets_path)


@lru_cache(maxsize=1)
def _warmup_once():
    warmup_numba(Settings())


def _analyze_subhalo_impl(subhalo_id, *, base='sims.TNG/TNG50-1/output', settings=None,
                    output_dir=None, catalog_path=None, reader=None, offsets_path=None,
                    azimuth_deg=0., background='stellar', q_max=0.75, make_plot=True,
                    stellar_log_levels=None, total_log_levels=None, view_radius_kpc=None,
                    faceon_gas_log_levels=None, raise_on_error=True, verbose=True,
                    full_extent=False, resume=False):
    """Analyze exactly one ID and return a JSON-serializable result dictionary.

    Figures are saved/closed; no figure or particle array is retained. Full
    Gaussian parameters are returned for fresh fits; no JSON files are written.
    By default each call computes a new attempt. resume=True reuses a matching
    completed CSV record (resumed=True); it has no full Gaussian parameters.
    Three-start records can be reused in single-start mode, not vice versa.
    The CSV is committed even after
    a measurement/plot error; raise_on_error=False returns failed records to your
    pipeline. KeyboardInterrupt is logged and always re-raised.

    full_extent=True determines a covering radius after computing the viewing
    frame, retaining all bound particles. It leaves the fitting kernels unchanged.

    q_max flags the previous q<=0.75 selection; it does not hide the measurement
    or prevent plotting. selected = angle_usable AND q_cut_pass. Use q_max=None
    to disable that cut. Low-quality fits still have delta_pa_raw_deg; their
    delta_pa_deg is None. No automatic candidate selection or ID iteration.
    """
    if isinstance(subhalo_id, bool) or not isinstance(subhalo_id, (int, np.integer)) or subhalo_id < 0:
        raise ValueError('subhalo_id must be a nonnegative integer')
    sid = int(subhalo_id)
    settings = settings or Settings()
    settings.validate()
    if not np.isfinite(azimuth_deg):
        raise ValueError('azimuth_deg must be finite')
    if q_max is not None and (not np.isfinite(q_max) or not 0 < q_max <= 1):
        raise ValueError('q_max must be in (0,1] or None')
    if background not in ('stellar', 'total'):
        raise ValueError('background must be stellar or total')
    context = _run_context(base, settings, output_dir, catalog_path, offsets_path, azimuth_deg, q_max,
                           full_extent=full_extent)
    if resume:
        previous = _resume_record(sid, context, settings, full_extent,
                                  read_latest_catalog(context['catalog']))
        if previous is not None:
            if verbose:
                print(f'Subhalo {sid}: already complete; skipped ({context["catalog"]})', flush=True)
            return previous
    base, offsets_path = context['base'], context['offsets_path']
    output, catalog = context['output'], context['catalog']
    output.mkdir(parents=True, exist_ok=True)
    attempt = uuid.uuid4().hex
    prefix = f'snap{settings.snapshot:03d}_subhalo_{sid:07d}_{attempt[:12]}'
    figure_path = output/f'{prefix}_edgeon.png'
    configuration, fingerprint = context['configuration'], context['fingerprint']
    record = dict(subhalo_id=sid, snapshot=settings.snapshot, attempt_id=attempt,
                  fit_starts=settings.fit_starts,
                  process_pid=os.getpid(),
                  run_fingerprint=fingerprint, status='running', stage='starting',
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  settings=asdict(settings), simulation_base=base, configuration=configuration,
                  light_definition='Current true-stellar mass as light proxy; not band luminosity',
                  mass_definition='Bound PartType0+1+4+5; includes winds and BH dynamical Masses',
                  gaussian_definition='F/(2*pi*q*sigma_major^2)*exp[-(u^2+v^2/q^2)/(2*sigma_major^2)]',
                  geometry_definition='Each group shares its own q/PA/center; groups are independent',
                  surface_density_units='Msun/kpc^2', pa_convention='CCW from image +x modulo 180 deg',
                  aperture=settings.aperture, radius_kpc=settings.radius_kpc,
                  pixels=settings.pixels, smoothing_kpc=settings.smoothing_kpc,
                  ngauss_per_group=settings.ngauss, azimuth_deg=float(azimuth_deg % 360),
                  full_extent=bool(full_extent),
                  q_max=q_max, q_cut_pass=False, angle_usable=False, selected=False,
                  figure_path=None, parameters_path=None, catalog_path=str(catalog), error='')
    began = time.perf_counter()
    stage_started = began
    timings = {}
    caught = None
    light = mass = components = fig = faceon_stars = faceon_gas = None

    def stage(name):
        nonlocal stage_started
        now = time.perf_counter()
        previous_stage = record['stage']
        timings[previous_stage] = timings.get(previous_stage, 0.) + now-stage_started
        stage_started = now
        record['stage'] = name
        if verbose:
            print(f'Subhalo {sid}: {name}', flush=True)

    try:
        stage('metadata')
        reader = reader or get_reader(base, settings.snapshot, settings.chunk_particles, offsets_path)
        if getattr(reader, 'snapshot', settings.snapshot) != settings.snapshot:
            raise ValueError('Reader snapshot does not match Settings.snapshot')
        if hasattr(reader, 'base') and Path(reader.base).resolve() != Path(base):
            raise ValueError('Reader base does not match the requested simulation path')
        meta = reader.metadata(sid)
        if meta['flag'] == 0:
            raise ValueError('SubhaloFlag=0')
        radius = settings.orientation_radius_kpc
        if radius is None:
            rhalf = meta.get('rhalf_kpc')
            if rhalf is None or not np.isfinite(rhalf) or rhalf <= 0:
                raise ValueError('Missing/invalid stellar half-mass radius; set orientation_radius_kpc explicitly')
            radius = 2*rhalf
        resolved = replace(settings, orientation_radius_kpc=float(radius))
        record.update(redshift=reader.redshift, rhalf_kpc=meta.get('rhalf_kpc'),
                      resolved_settings=asdict(resolved), origin_simulation_ckpc_h=meta['center'],
                      orientation_method='2rhalf' if settings.orientation_radius_kpc is None else 'fixed_radius',
                      orientation_radius_kpc=float(radius))
        if settings.use_numba and NUMBA_AVAILABLE:
            stage('warmup')
            _warmup_once()
        stage('orientation')
        basis, bulk, nstar = edgeon_basis(reader, meta, resolved)
        azimuth = np.radians(azimuth_deg % 360)
        ex, ey, los = basis
        basis = np.vstack([np.cos(azimuth)*ex+np.sin(azimuth)*los, ey,
                           -np.sin(azimuth)*ex+np.cos(azimuth)*los])
        record.update(basis_rows_x_y_los=basis, stellar_bulk_kms=bulk, orientation_nstar=nstar)
        for label, axis in (('los', basis[2]), ('jhat', basis[1])):
            for coordinate, value in zip('xyz', axis):
                record[f'{label}_{coordinate}'] = float(value)
        if full_extent:
            stage('full_extent')
            fit_radius, audit = all_bound_extent(reader, meta, basis, resolved)
            resolved = replace(resolved, radius_kpc=fit_radius)
            settings = replace(settings, radius_kpc=fit_radius)
            extent_context = _run_context(base, settings, output_dir, catalog_path,
                                          offsets_path, azimuth_deg, q_max, full_extent=True)
            record.update(settings=asdict(settings), resolved_settings=asdict(resolved),
                          radius_kpc=fit_radius, full_extent_audit=audit,
                          configuration=extent_context['configuration'],
                          run_fingerprint=extent_context['fingerprint'])
            if verbose:
                print(f'  Full bound extent: max radius={audit["maximum_particle_radius_kpc"]:.3f} kpc; '
                      f'fit radius={fit_radius:g} kpc', flush=True)
        stage('projection')
        light, mass, components, counts, edges = project_maps(reader, meta, basis, resolved)
        if full_extent:
            if counts != audit['particle_counts']:
                raise ValueError('Full-extent projection omitted bound particles')
            np.testing.assert_allclose(mass.sum(), audit['all_bound_mass_msun'], rtol=1e-10)
            np.testing.assert_allclose(light.sum(), audit['true_stellar_mass_msun'], rtol=1e-10)
            record['full_extent_audit']['counts_and_mass_conservation_verified'] = True
        record.update(aperture_particle_counts=counts, pixel_edges_kpc=edges,
                      stellar_mass_in_aperture_msun=float(light.sum()), total_mass_in_aperture_msun=float(mass.sum()))
        for pt, label in ((0, 'gas'), (1, 'dm'), (4, 'stars_and_winds'), (5, 'bh_dynamical')):
            record[f'{label}_mass_in_aperture_msun'] = float(components[pt].sum())
        for name, image in (('light', light), ('mass', mass)):
            stage(f'fit_{name}')
            def heartbeat(**details):
                if verbose:
                    print(f"  {name}: start {details['start']}/{resolved.fit_starts}, evaluations={details['kernel_evaluations']}", flush=True)
            fitted, _, _ = fit_mge(image, resolved, heartbeat if verbose else None)
            record[name] = fitted
            record.update({f'pa_{name}_deg': fitted['pa_deg'], f'q_{name}': fitted['q'],
                           f'center_{name}_x_kpc': float(fitted['center_kpc'][0]),
                           f'center_{name}_y_kpc': float(fitted['center_kpc'][1])})
            for key in ('success', 'fractional_l1', 'center_at_bound', 'q_at_lower_bound', 'n_effective'):
                record[f'{key}_{name}'] = fitted[key]
        delta = pa_difference(record['light']['pa_deg'], record['mass']['pa_deg'])
        usable = all(_fit_is_usable(record[name], resolved) for name in ('light', 'mass'))
        q_pass = q_max is None or all(record[name]['q'] <= q_max for name in ('light', 'mass'))
        reasons = []
        for name in ('light', 'mass'):
            fitted = record[name]
            if not fitted['success']:
                reasons.append(f'{name}: solver did not converge')
            if fitted['q'] >= settings.pa_q_limit:
                reasons.append(f'{name}: nearly round, PA uncertain')
            if fitted['fractional_l1'] > settings.maximum_fractional_l1:
                reasons.append(f'{name}: large fractional L1 residual')
            if fitted['center_at_bound'] or fitted['q_at_lower_bound']:
                reasons.append(f'{name}: center or q at fit bound')
        record.update(delta_pa_raw_deg=delta, delta_pa_deg=delta if usable else None,
                      angle_usable=bool(usable), q_cut_pass=bool(q_pass), selected=bool(usable and q_pass),
                      status='ok' if usable else 'review', quality_notes=reasons,
                      backend=record['light']['backend'])
        if make_plot:
            stage('faceon_projection')
            faceon_stars, faceon_gas, faceon_basis, faceon_counts = project_faceon_maps(
                reader, meta, basis, resolved)
            record['faceon_projection'] = dict(
                basis_rows_x_y_los=faceon_basis, los_definition='Parallel to stellar J',
                aperture=resolved.aperture, radius_kpc=resolved.radius_kpc,
                counts_gas_and_type4_including_winds=faceon_counts,
                stellar_mass_in_aperture_msun=float(faceon_stars.sum()),
                gas_mass_in_aperture_msun=float(faceon_gas.sum()),
                gas_definition='Bound PartType0 only; no temperature or SFR selection',
                used_for_mge_fitting=False)
            stage('plot')
            fig, plot_info = plot_surface_density_overlay(
                light, mass, record['light'], record['mass'], resolved, sid,
                background=background, stellar_log_levels=stellar_log_levels,
                total_log_levels=total_log_levels, view_radius_kpc=view_radius_kpc,
                faceon_stars=faceon_stars, faceon_gas=faceon_gas,
                faceon_gas_log_levels=faceon_gas_log_levels)
            record['plot'] = plot_info
            # Keep q-selection separate from whether the position angles are usable.
            fig.axes[0].text(.02, .84, f'q cut <= {q_max}: {q_pass}; selected={usable and q_pass}',
                             transform=fig.axes[0].transAxes, color='white', fontsize=9,
                             bbox=dict(facecolor='black', edgecolor='none', alpha=.6))
            temporary = figure_path.with_suffix('.png.tmp')
            fig.savefig(temporary, format='png', dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
            temporary.replace(figure_path)
            record['figure_path'] = str(figure_path)
        stage('complete')
    except (Exception, KeyboardInterrupt) as error:
        caught = error
        record.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=' '.join(f'{type(error).__name__}: {error}'.splitlines()),
                      traceback=traceback.format_exc(), selected=False)
    finally:
        if fig is not None:
            import matplotlib.pyplot as plt
            plt.close(fig)
        light = mass = components = fig = faceon_stars = faceon_gas = image = _ = None
    timings[record['stage']] = timings.get(record['stage'], 0.) + time.perf_counter()-stage_started
    record['timings_s'] = timings  # Return-only diagnostics; preserve catalog schema.
    record.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.perf_counter()-began)
    append_catalog(catalog, record)
    if verbose:
        print(f"Subhalo {sid}: {record['status']}; catalog saved: {catalog}", flush=True)
    if caught is not None:
        # The error summary is persisted. Drop inactive solver/HDF5
        # frames, which otherwise can retain large arrays in notebook errors.
        chain, seen = caught, set()
        while chain is not None and id(chain) not in seen:
            seen.add(id(chain))
            traceback.clear_frames(chain.__traceback__)
            chain.__traceback__ = None
            next_error = chain.__cause__ or chain.__context__
            chain.__cause__ = chain.__context__ = None
            chain = next_error
    if caught is not None and (raise_on_error or isinstance(caught, KeyboardInterrupt)):
        raise caught from None
    return _clean_json(record)


def current_rss_mb():
    """Current RSS (not the lifetime peak); psutil is an optional fallback."""
    try:
        pages = int(Path('/proc/self/statm').read_text().split()[1])
        return pages*os.sysconf('SC_PAGE_SIZE')/2**20
    except (OSError, ValueError, IndexError):
        try:
            import psutil
            return psutil.Process().memory_info().rss/2**20
        except (ImportError, OSError):
            return None


@lru_cache(maxsize=1)
def _trim_function():
    # glibc only. Other platforms/allocators simply skip native heap trimming.
    if not sys.platform.startswith('linux'):
        return None
    try:
        import ctypes
        function = ctypes.CDLL(None).malloc_trim
        function.argtypes = [ctypes.c_size_t]
        function.restype = ctypes.c_int
        return function
    except (AttributeError, OSError):
        return None


def release_cached_memory():
    """Collect after computation frames have returned, then try glibc trimming.

    This cannot reclaim arrays still referenced by the caller or guarantee that
    all native-library caches return memory. Use process isolation for that.
    """
    before = current_rss_mb()
    collected = gc.collect()
    trim = _trim_function()
    trimmed = bool(trim(0)) if trim is not None else None
    return dict(process_pid=os.getpid(), rss_before_mb=before, rss_after_mb=current_rss_mb(),
                gc_collected=collected, glibc_trim_supported=trim is not None,
                glibc_trim_released_memory=trimmed)


def analyze_subhalo(subhalo_id, **kwargs):
    """Analyze one ID with the keyword arguments of _analyze_subhalo_impl.

    Cleanup runs AFTER the computation frame is released, on success or failure.
    memory_cleanup is a return-only diagnostic; CSV columns stay unchanged.
    Native allocator caches may still persist: analyze_subhalo_isolated starts
    a fresh child per ID and waits for it to exit, for stronger memory bounds.
    """
    result = None
    try:
        result = _analyze_subhalo_impl(subhalo_id, **kwargs)
        return result
    finally:
        diagnostics = release_cached_memory()
        if result is not None:
            result['memory_cleanup'] = diagnostics


def _isolated_worker(connection, subhalo_id, kwargs):
    """Module-level spawn target; send only compact records through the pipe."""
    os.environ['MPLBACKEND'] = 'Agg'
    try:
        values = kwargs.pop('settings', None)
        if values is not None:
            kwargs['settings'] = Settings(**values)
        # Persist ordinary measurement failures and return the record to parent.
        kwargs['raise_on_error'] = False
        result = analyze_subhalo(subhalo_id, **kwargs)
        connection.send(dict(record=result))
    except BaseException as error:
        connection.send(dict(error=f'{type(error).__name__}: {error}',
                             traceback=traceback.format_exc(),
                             interrupted=isinstance(error, KeyboardInterrupt)))
    finally:
        connection.close()


def analyze_subhalo_isolated(subhalo_id, *, timeout_s=None, **kwargs):
    """Same one-ID task in a fresh spawned process; child fully exits per call.

    Import this file as a module in Jupyter; don't define the target in a cell.
    reader= is deliberately unsupported: the child builds its own small index.
    Child imports, indexing and JIT repeat per object (slower, stronger memory
    isolation). The calling kernel's existing arrays/history are not cleared.
    CSV/optional PNG are written by the child; no JSON files or large arrays.
    Every call starts a new child; resume=True lets it skip completed measurements.
    """
    if isinstance(subhalo_id, bool) or not isinstance(subhalo_id, (int, np.integer)) or subhalo_id < 0:
        raise ValueError('subhalo_id must be a nonnegative integer')
    if timeout_s is not None and (not np.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError('timeout_s must be positive or None')
    if kwargs.get('reader') is not None:
        raise ValueError('Process isolation builds its own reader; omit reader=')
    if __name__ == '__main__':
        raise RuntimeError('For isolation, import tng_single_subhalo_mge as a module rather than using %run')
    import multiprocessing as mp
    kwargs = dict(kwargs)
    kwargs.pop('reader', None)
    requested_raise = kwargs.pop('raise_on_error', True)
    values = kwargs.get('settings')
    if values is not None:
        values.validate()
        kwargs['settings'] = asdict(values)
    kwargs = _clean_json(kwargs)
    context = mp.get_context('spawn')
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_isolated_worker, args=(send, int(subhalo_id), kwargs))
    started = time.monotonic()
    message = None
    pid = None
    try:
        process.start()
        pid = process.pid
        send.close()
        while True:
            if receive.poll(.2):
                try:
                    message = receive.recv()
                except EOFError:
                    process.join(timeout=1)
                    raise RuntimeError(f'Subhalo worker {pid} exited without a result (exitcode={process.exitcode}); inspect its output and catalog') from None
                break
            if not process.is_alive():
                process.join()
                if receive.poll(.1):
                    continue
                raise RuntimeError(f'Subhalo worker {pid} exited without a result (exitcode={process.exitcode}); it may have been killed by the memory limit')
            if timeout_s is not None and time.monotonic()-started > timeout_s:
                raise TimeoutError(f'Subhalo {subhalo_id} exceeded timeout_s={timeout_s}')
    finally:
        if pid is not None:
            process.join(timeout=2 if message is not None else 0)
            if process.is_alive():
                process.terminate()
                process.join()
            exitcode = process.exitcode
            process.close()
        receive.close()
        send.close()
        # Only small Python records enter this process.
        release_cached_memory()
    if 'record' not in message:
        if message.get('interrupted'):
            raise KeyboardInterrupt(message['error'])
        raise RuntimeError(message.get('error', 'Worker failed before producing a catalog record'))
    result = message['record']
    result['isolation'] = dict(worker_started=True, worker_pid=pid, worker_exitcode=exitcode, worker_exited=True,
                               parent_pid=os.getpid(), parent_rss_mb=current_rss_mb())
    if requested_raise and result['status'] in ('failed', 'interrupted'):
        raise RuntimeError(result.get('error') or result['status'])
    return result


def read_catalog_ids(path, snapshot):
    """Read IDs exactly, including integer-valued CSV values such as 417374.0."""
    def integer(value, column, line):
        try:
            parsed = Decimal(str(value).strip())
        except InvalidOperation:
            raise ValueError(f'CSV line {line}: invalid {column}={value!r}') from None
        if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
            raise ValueError(f'CSV line {line}: {column} must be a nonnegative integer')
        return int(parsed)

    ids, seen = [], set()
    with Path(path).expanduser().open(newline='', encoding='utf-8-sig') as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames is None:
            raise ValueError('Input catalog is empty; expected a subhalo_id column')
        rows.fieldnames = [name.strip().lower() for name in rows.fieldnames]
        if rows.fieldnames.count('subhalo_id') != 1:
            raise ValueError('Input catalog must have exactly one subhalo_id column')
        if rows.fieldnames.count('snapshot') > 1:
            raise ValueError('Duplicate snapshot columns in input catalog')
        for row in rows:
            if None in row:
                raise ValueError(f'CSV line {rows.line_num}: too many columns')
            if not any(str(value or '').strip() for value in row.values()):
                continue
            if 'snapshot' in row and integer(row['snapshot'], 'snapshot', rows.line_num) != snapshot:
                continue
            sid = integer(row['subhalo_id'], 'subhalo_id', rows.line_num)
            if sid not in seen:
                ids.append(sid)
                seen.add(sid)
    if not ids:
        raise ValueError(f'No subhalo IDs for snapshot {snapshot} in input catalog')
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('subhalo_id', type=int, nargs='?')
    parser.add_argument('--input-catalog', type=Path, help='CSV with subhalo_id; optional snapshot column')
    parser.add_argument('--base', default='sims.TNG/TNG50-1/output')
    parser.add_argument('--snapshot', type=int, default=39)
    parser.add_argument('--output', default=None)
    parser.add_argument('--catalog', default=None, help='Append to this catalog; default OUTPUT/catalog.csv')
    parser.add_argument('--offsets', default=None)
    parser.add_argument('--radius', type=float, default=None, help='Fixed fit radius in kpc; single-ID default20; batch default automatic full extent')
    parser.add_argument('--full-extent', action='store_true', help='Automatically cover all bound particles (batch default unless --radius is given)')
    parser.add_argument('--orientation-radius', type=float, default=None, help='Stellar-J radius; single-ID default2*rhalf; batch default20 kpc')
    parser.add_argument('--aperture', choices=('sphere', 'cylinder'), default='cylinder')
    parser.add_argument('--azimuth', type=float, default=0., help='Rotate LOS around stellar J; remains edge-on')
    parser.add_argument('--pixels', type=int, default=None, help='Single-ID default128; batch default512')
    parser.add_argument('--smoothing', type=float, default=.4, help='Common circular numerical smoothing, kpc')
    parser.add_argument('--chunk-particles', type=int, default=100_000)
    parser.add_argument('--max-nfev', type=int, default=None, help='Single-ID default400; batch default600')
    parser.add_argument('--fit-starts', type=int, choices=(1, 3), default=3,
                        help='Initial PA searches per map: 1 for screening, 3 for comparison (default)')
    parser.add_argument('--minimum-stars', type=int, default=1000)
    q_options = parser.add_mutually_exclusive_group()
    q_options.add_argument('--q-max', type=float, default=None, help='Candidate q cut; single-ID default.75; batch default disabled')
    q_options.add_argument('--no-q-cut', action='store_true', help='Disable candidate q cut; retain original PA-quality checks')
    parser.add_argument('--background', choices=('stellar', 'total'), default='stellar')
    parser.add_argument('--stellar-levels', type=float, nargs='+', help='Physical log10 Sigma contour levels')
    parser.add_argument('--total-levels', type=float, nargs='+')
    parser.add_argument('--faceon-gas-levels', type=float, nargs='+', help='Face-on gas physical log10 Sigma contours')
    parser.add_argument('--view-radius', type=float, default=None, help='Display-only extent; does not change fit')
    parser.add_argument('--no-numba', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--check-resume', action='store_true',
                        help='Show skip counts and pending reasons without fitting or writing outputs')
    resume_options = parser.add_mutually_exclusive_group()
    resume_options.add_argument('--resume', dest='resume', action='store_true', default=None,
                                help='Skip matching complete objects (batch default); retry failed/interrupted objects')
    resume_options.add_argument('--force', dest='resume', action='store_false',
                                help='Recompute requested objects and append new attempts')
    args = parser.parse_args(argv)
    batch = args.input_catalog is not None
    if batch == (args.subhalo_id is not None):
        parser.error('Provide either one positional subhalo_id or --input-catalog, not both')
    if args.full_extent and args.radius is not None:
        parser.error('--full-extent and --radius select different fit scopes; choose one')
    if args.check_resume and args.resume is False:
        parser.error('--check-resume and --force cannot be combined')
    full_extent = args.full_extent or (batch and args.radius is None)
    if batch:
        try:
            ids = read_catalog_ids(args.input_catalog, args.snapshot)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    else:
        ids = [args.subhalo_id]
    output = args.output or (f'edgeon_full_extent_snap{args.snapshot:03d}' if batch and full_extent else None)
    destination = Path(args.catalog).resolve() if args.catalog else Path(output or f'edgeon_single_snap{args.snapshot:03d}').resolve()/'catalog.csv'
    if batch and destination == args.input_catalog.expanduser().resolve():
        parser.error('Input and output catalogs must be different files')
    q_max = args.q_max if args.q_max is not None else (None if batch or args.no_q_cut else .75)
    orientation_radius = args.orientation_radius if args.orientation_radius is not None else (20. if batch else None)
    settings = Settings(snapshot=args.snapshot, radius_kpc=args.radius if args.radius is not None else 20.,
                        orientation_radius_kpc=orientation_radius,
                        aperture=args.aperture, pixels=args.pixels if args.pixels is not None else (512 if batch else 128),
                        smoothing_kpc=args.smoothing, chunk_particles=args.chunk_particles,
                        max_nfev=args.max_nfev if args.max_nfev is not None else (600 if batch else 400),
                        fit_starts=args.fit_starts,
                        minimum_stars=args.minimum_stars, use_numba=not args.no_numba)
    settings.validate()
    resume = args.check_resume or (batch if args.resume is None else args.resume)
    context = _run_context(args.base, settings, output, args.catalog, args.offsets, args.azimuth, q_max,
                           full_extent=full_extent)
    latest = read_latest_catalog(destination) if resume else {}
    print(f'Resume={"on" if resume else "off"}; catalog={destination}; '
          f'file={"found" if destination.is_file() else "missing"}; saved_objects={len(latest)}; '
          f'fit_starts={settings.fit_starts}', flush=True)
    if resume:
        pending, reason_counts = {}, {}
        for sid in ids:
            reason = _resume_reason(sid, context, settings, full_extent, latest)
            if reason is not None:
                pending[sid] = reason
                reason_counts[reason] = reason_counts.get(reason, 0)+1
        print(f'Resume plan: skip={len(ids)-len(pending)}, compute={len(pending)}, total={len(ids)}', flush=True)
        if reason_counts:
            print('Pending reasons: '+json.dumps(reason_counts, sort_keys=True), flush=True)
        if args.check_resume:
            for sid, reason in list(pending.items())[:20]:
                print(f'  Subhalo {sid}: {reason}', flush=True)
            if len(pending) > 20:
                print(f'  ... {len(pending)-20} more pending objects', flush=True)
            print('Check only: no particle reads, fits or catalog writes.', flush=True)
            return 0
    outcomes = {}
    skipped = processed = 0
    for index, sid in enumerate(ids, 1):
        if batch:
            print(f'[{index}/{len(ids)}] snapshot {args.snapshot}, subhalo {sid}', flush=True)
        previous = _resume_record(sid, context, settings, full_extent, latest) if resume else None
        if previous is not None:
            skipped += 1
            print(f'  Already complete ({previous["status"]}, starts={previous["fit_starts"]}); skipped.', flush=True)
            continue
        if resume:
            print(f'  Computing: {pending[sid]}', flush=True)
        record = analyze_subhalo(sid, base=args.base, settings=settings,
                                 output_dir=output, catalog_path=args.catalog, offsets_path=args.offsets,
                                 azimuth_deg=args.azimuth, background=args.background, q_max=q_max,
                                 make_plot=not args.no_plot, stellar_log_levels=args.stellar_levels,
                                 total_log_levels=args.total_levels, view_radius_kpc=args.view_radius,
                                 faceon_gas_log_levels=args.faceon_gas_levels, full_extent=full_extent,
                                 raise_on_error=not batch)
        processed += 1
        outcomes[record['status']] = outcomes.get(record['status'], 0)+1
        print(json.dumps({key: record.get(key) for key in ('subhalo_id', 'status', 'pa_light_deg', 'pa_mass_deg',
              'delta_pa_raw_deg', 'delta_pa_deg', 'q_light', 'q_mass', 'selected', 'figure_path')}, indent=2))
        del record
    if batch:
        print(json.dumps(dict(processed=processed, skipped=skipped, outcomes=outcomes, catalog=str(destination)), indent=2))
    return 1 if outcomes.get('failed', 0) else 0


if __name__ == '__main__':
    sys.exit(main())

