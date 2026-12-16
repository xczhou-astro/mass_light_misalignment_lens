#!/usr/bin/env python3
"""Find disk galaxies in IllustrisTNG simulations (TNG100-1, TNG50-1, etc.).

Runs in TNG JupyterLab or local environments with mounted/downloaded simulation data.
Follows the official TNG file structures and kinematics/morphology criteria:
- Kinematic rotational support: kappa_co >= 0.45, counterrotating fraction <= 0.25
- 3D inertia shape: c/a <= 0.5 (flat disk), b/a >= 0.65 (oblate/axisymmetric)
- Alignment: angle between stellar spin and minor axis of mass tensor <= 20 deg
- Cosmological subhalo flag == 1, minimum stellar mass and particle resolution.

Outputs:
1. disk_ids.csv: Clean CSV containing subhalo_id (compatible with tng_single_subhalo_mge.py)
2. morphology.csv: Full kinematic and morphological measurements for all evaluated galaxies
3. summary.json & selection_configuration.json: Execution metadata and summary statistics

CLI Usage in TNG JupyterLab:
    python tng_find_disks.py --simulation TNG100-1 --snapshot 39
    python tng_find_disks.py --simulation TNG100-1 --snapshot 39 --min-stellar-mass 3e9 --limit 100
    python tng_find_disks.py --simulation TNG100-1 --snapshot 99 --output-dir tng100_disks_z0

Python / Jupyter API:
    from tng_find_disks import find_disks, DiskSelectionConfig
    disks_df, full_df = find_disks(simulation="TNG100-1", snapshot=39, limit=50)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import h5py
import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(**kwargs):
        return lambda fn: fn


@dataclass
class DiskSelectionConfig:
    simulation: str = "TNG100-1"
    snapshot: int = 39
    base: Optional[str] = None
    offsets_path: Optional[str] = None

    # Preselection thresholds on Group Catalog
    min_stellar_mass: float = 1e9          # Msun
    min_rhalf_kpc: float = 0.8             # physical kpc
    min_stars: int = 500                   # minimum SubhaloLenType[4]
    require_subhalo_flag: bool = True      # SubhaloFlag == 1

    # Aperture for kinematics & morphology
    aperture_rhalf: float = 2.0            # Measure within 2 * stellar half-mass radius
    fixed_aperture_kpc: Optional[float] = None  # If set, overrides aperture_rhalf

    # Disk morphological & kinematic thresholds
    kappa_co_min: float = 0.45             # Fraction of KE in corotation (Correa et al. 2017)
    counter_fraction_max: float = 0.25     # Mass fraction with lz < 0
    ca_max: float = 0.50                   # c/a thickness ratio (inertia tensor)
    ba_min: float = 0.65                   # b/a axisymmetry ratio (inertia tensor)
    spin_shape_max_deg: float = 20.0       # Angle between spin J and minor axis c

    # Execution settings
    chunk_particles: int = 100_000
    use_numba: bool = True
    output_dir: Optional[str] = None
    resume: bool = True
    verbose: bool = True


def resolve_tng_paths(simulation: str, base: Optional[str] = None, offsets_path: Optional[str] = None) -> Tuple[Path, Optional[Path]]:
    """Resolve the base output path and offsets path in TNG JupyterLab or custom locations."""
    if base is not None:
        base_path = Path(base)
    else:
        # Standard paths in TNG JupyterLab
        candidates = [
            Path(f"sims.TNG/{simulation}/output"),
            Path(f"/home/tnguser/sims.TNG/{simulation}/output"),
        ]
        # Alternate internal simulation names
        alt_names = {
            "TNG100-1": ["L75n1820TNG", "TNG100-1"],
            "TNG50-1": ["L35n2160TNG", "TNG50-1"],
            "TNG300-1": ["L205n2500TNG", "TNG300-1"],
        }
        for name in alt_names.get(simulation, [simulation]):
            candidates.append(Path(f"sims.TNG/{name}/output"))
            candidates.append(Path(f"/home/tnguser/sims.TNG/{name}/output"))

        base_path = None
        for cand in candidates:
            if cand.exists():
                base_path = cand
                break
        if base_path is None:
            # Fallback to default relative path
            base_path = Path(f"sims.TNG/{simulation}/output")

    off_path = Path(offsets_path) if offsets_path else None
    return base_path, off_path


def _ordered_files(directory: Path, pattern: str) -> List[Path]:
    if not directory.is_dir():
        return []
    files = list(directory.glob(pattern))
    try:
        return sorted(files, key=lambda p: int(p.name.split(".")[-2]))
    except (ValueError, IndexError):
        return sorted(files)


class TNGDataLoader:
    """Reads group catalogs and streaming particle cutouts across contiguous HDF5 files."""

    def __init__(self, base: Path, snapshot: int, chunk_particles: int = 100_000, offsets_path: Optional[Path] = None):
        self.base = Path(base)
        self.snapshot = int(snapshot)
        self.chunk_particles = max(1000, int(chunk_particles))
        tag = f"{self.snapshot:03d}"

        snap_dir = self.base / f"snapdir_{tag}"
        self.snap_files = _ordered_files(snap_dir, f"snap_{tag}.*.hdf5")
        if not self.snap_files:
            self.snap_files = _ordered_files(snap_dir, f"snapshot_{tag}.*.hdf5")

        gc_dir = self.base / f"groups_{tag}"
        self.gc_files = _ordered_files(gc_dir, f"fof_subhalo_tab_{tag}.*.hdf5")

        if not self.gc_files:
            raise FileNotFoundError(f"Missing group catalog files under {gc_dir}")
        if not self.snap_files:
            raise FileNotFoundError(f"Missing snapshot particle files under {snap_dir}")

        with h5py.File(self.snap_files[0], "r") as f:
            header = dict(f["Header"].attrs)
        self.a = float(header["Time"])
        self.h = float(header["HubbleParam"])
        self.box = float(header["BoxSize"])
        self.redshift = float(header["Redshift"])
        self.mass_table = np.asarray(header["MassTable"], dtype=float) * 1e10 / self.h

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
        self.gc_starts = np.r_[0, np.cumsum(gc_counts, dtype=np.int64)]
        self.total_subhalos = int(self.gc_starts[-1])

        self.offset_path = offsets_path if offsets_path else self.base.parent / "postprocessing" / "offsets" / f"offsets_{tag}.hdf5"
        if not self.offset_path.is_file():
            raise FileNotFoundError(f"Missing official particle offsets file: {self.offset_path}")

    def query_preselection(self, config: DiskSelectionConfig) -> List[Dict]:
        """Scan group catalog headers/metadata to identify subhalos meeting basic stellar criteria."""
        preselected = []
        min_mstar = config.min_stellar_mass
        min_rhalf = config.min_rhalf_kpc
        min_stars = config.min_stars
        require_flag = config.require_subhalo_flag

        for file_idx, gc_path in enumerate(self.gc_files):
            start_sid = self.gc_starts[file_idx]
            with h5py.File(gc_path, "r") as f:
                if "Subhalo" not in f:
                    continue
                sh = f["Subhalo"]
                n_sub = len(sh["SubhaloMassType"])
                if n_sub == 0:
                    continue

                mass_stars = np.asarray(sh["SubhaloMassType"][:, 4], dtype=float) * 1e10 / self.h
                lengths_stars = np.asarray(sh["SubhaloLenType"][:, 4], dtype=np.int64)
                rhalf_stars = np.asarray(sh["SubhaloHalfmassRadType"][:, 4], dtype=float) * self.a / self.h
                pos = np.asarray(sh["SubhaloPos"], dtype=float)
                flags = np.asarray(sh["SubhaloFlag"], dtype=np.int32) if "SubhaloFlag" in sh else np.ones(n_sub, dtype=np.int32)

                mask = (mass_stars >= min_mstar) & (lengths_stars >= min_stars) & (rhalf_stars >= min_rhalf)
                if require_flag:
                    mask &= (flags == 1)

                indices = np.where(mask)[0]
                for idx in indices:
                    sid = int(start_sid + idx)
                    preselected.append({
                        "subhalo_id": sid,
                        "mstar_catalog_msun": float(mass_stars[idx]),
                        "rhalf_kpc": float(rhalf_stars[idx]),
                        "nstar_catalog": int(lengths_stars[idx]),
                        "subhalo_flag": int(flags[idx]),
                        "center_ckpc_per_h": pos[idx].tolist(),
                    })
        return preselected

    def get_subhalo_meta(self, sid: int) -> Dict:
        """Fetch metadata and particle offsets for a single subhalo."""
        if not 0 <= sid < self.total_subhalos:
            raise ValueError(f"Subhalo ID {sid} out of range [0, {self.total_subhalos})")
        gc_idx = int(np.searchsorted(self.gc_starts, sid, side="right") - 1)
        row = sid - int(self.gc_starts[gc_idx])

        with h5py.File(self.gc_files[gc_idx], "r") as f:
            sh = f["Subhalo"]
            center = np.asarray(sh["SubhaloPos"][row], dtype=float)
            lengths = np.asarray(sh["SubhaloLenType"][row], dtype=np.int64)
            mass_stars = float(sh["SubhaloMassType"][row, 4]) * 1e10 / self.h
            rhalf = float(sh["SubhaloHalfmassRadType"][row, 4]) * self.a / self.h
            flag = int(sh["SubhaloFlag"][row]) if "SubhaloFlag" in sh else 1

        with h5py.File(self.offset_path, "r") as f:
            offsets = np.asarray(f["Subhalo/SnapByType"][sid], dtype=np.int64)

        return {
            "id": sid,
            "center": center,
            "lengths": lengths,
            "offsets": offsets,
            "mstar_catalog_msun": mass_stars,
            "rhalf_kpc": rhalf,
            "flag": flag,
        }

    def iter_star_particles(self, meta: Dict):
        """Yield blocks of physical coordinates (kpc), velocities (km/s), masses (Msun), and true-star bools."""
        pt = 4
        cursor = int(meta["offsets"][pt])
        remaining = int(meta["lengths"][pt])
        if remaining <= 0:
            return

        center = meta["center"]
        box = self.box
        a = self.a
        h = self.h
        sqrt_a = np.sqrt(a)

        while remaining:
            idx = int(np.searchsorted(self.starts[:, pt], cursor, side="right") - 1)
            local = cursor - int(self.starts[idx, pt])
            size = min(remaining, self.chunk_particles, int(self.counts[idx, pt]) - local)
            if size <= 0:
                raise ValueError("Invalid particle offset boundary")

            sl = slice(local, local + size)
            with h5py.File(self.snap_files[idx], "r") as f:
                g = f["PartType4"]
                coords = np.asarray(g["Coordinates"][sl], dtype=float)
                vels = np.asarray(g["Velocities"][sl], dtype=float)
                if "Masses" in g:
                    masses = np.asarray(g["Masses"][sl], dtype=float) * 1e10 / h
                else:
                    masses = np.full(size, self.mass_table[pt])
                real_stars = np.asarray(g["GFM_StellarFormationTime"][sl] > 0, dtype=bool)

            delta = coords - center
            delta -= box * np.rint(delta / box)
            pos_phys = delta * (a / h)
            vel_phys = vels * sqrt_a

            yield pos_phys, vel_phys, masses, real_stars
            cursor += size
            remaining -= size


# ---------------------------------------------------------------------------
# Morphology and Kinematics Evaluation Kernels
# ---------------------------------------------------------------------------

@njit(cache=False, nogil=True)
def _accumulate_stellar_kinematics(r, v, m, aperture_radius):
    """Accumulates angular momentum and kinetic energy components within aperture."""
    n = len(m)
    ap2 = aperture_radius * aperture_radius
    m_tot = 0.0
    px = 0.0
    py = 0.0
    pz = 0.0

    count = 0
    for i in range(n):
        if r[i, 0]**2 + r[i, 1]**2 + r[i, 2]**2 < ap2:
            m_tot += m[i]
            px += m[i] * v[i, 0]
            py += m[i] * v[i, 1]
            pz += m[i] * v[i, 2]
            count += 1

    return count, m_tot, px, py, pz


def measure_disk_morphology(r: np.ndarray, v: np.ndarray, m: np.ndarray, aperture_radius: float, config: DiskSelectionConfig) -> Dict:
    """Computes kappa_co, counter-rotating fraction, 3D inertia axis ratios c/a, b/a, and spin-shape alignment."""
    dist2 = np.sum(r * r, axis=1)
    mask = dist2 < aperture_radius**2
    r_ap = r[mask]
    v_ap = v[mask]
    m_ap = m[mask]

    n_stars = len(m_ap)
    if n_stars < 3 or m_ap.sum() <= 0:
        return {
            "is_disk": False,
            "status": "insufficient_stars",
            "nstar_ap": n_stars,
            "reasons": ["insufficient_stars"],
            "mstar_ap_msun": float(m_ap.sum()) if n_stars > 0 else 0.0,
            "kappa_co": None, "c_over_a": None, "b_over_a": None,
            "counter_fraction": None, "spin_shape_angle_deg": None,
        }

    m_tot = m_ap.sum()
    bulk_v = np.sum(m_ap[:, None] * v_ap, axis=0) / m_tot
    v_rel = v_ap - bulk_v

    # Specific & total angular momentum
    j_vecs = np.cross(r_ap, v_rel)
    J_tot = np.sum(m_ap[:, None] * j_vecs, axis=0)
    J_norm = np.linalg.norm(J_tot)

    if J_norm <= 0 or not np.isfinite(J_norm):
        return {
            "is_disk": False,
            "status": "undefined_spin",
            "nstar_ap": n_stars,
            "reasons": ["undefined_spin"],
            "mstar_ap_msun": float(m_tot),
            "kappa_co": None, "c_over_a": None, "b_over_a": None,
            "counter_fraction": None, "spin_shape_angle_deg": None,
        }

    jhat = J_tot / J_norm
    lz = j_vecs @ jhat
    R2 = np.maximum(dist2[mask] - (r_ap @ jhat)**2, 0.0)
    vphi2 = np.divide(lz**2, R2, out=np.zeros(n_stars), where=R2 > 1e-12)

    tot_kinetic = np.sum(m_ap * np.sum(v_rel * v_rel, axis=1))
    corotating_kinetic = np.sum(m_ap[lz > 0] * vphi2[lz > 0])
    kappa_co = float(corotating_kinetic / tot_kinetic) if tot_kinetic > 0 else 0.0

    counter_mass = float(np.sum(m_ap[lz < 0]))
    counter_fraction = counter_mass / m_tot

    # 3D Mass inertia tensor
    centroid = np.sum(m_ap[:, None] * r_ap, axis=0) / m_tot
    d_pos = r_ap - centroid
    tensor = (d_pos.T * m_ap) @ d_pos / m_tot
    eigvals, eigvecs = np.linalg.eigh(tensor)
    # eigvals are sorted in ascending order: I1 <= I2 <= I3 (corresponding to c <= b <= a)
    c_over_a = float(np.sqrt(max(eigvals[0], 0.0) / max(eigvals[2], 1e-12)))
    b_over_a = float(np.sqrt(max(eigvals[1], 0.0) / max(eigvals[2], 1e-12)))

    # Minor axis vector is eigvecs[:, 0]
    minor_axis = eigvecs[:, 0]
    alignment_cos = np.clip(abs(jhat @ minor_axis), 0.0, 1.0)
    spin_shape_angle_deg = float(np.degrees(np.arccos(alignment_cos)))
    spin_coherence = float(J_norm / np.sum(m_ap * np.linalg.norm(j_vecs, axis=1)))

    # Evaluate criteria
    reasons = []
    if n_stars < config.min_stars:
        reasons.append("insufficient_stars")
    if kappa_co < config.kappa_co_min:
        reasons.append("low_rotation_support")
    if c_over_a > config.ca_max:
        reasons.append("not_flat")
    if b_over_a < config.ba_min:
        reasons.append("not_oblate")
    if counter_fraction > config.counter_fraction_max:
        reasons.append("counterrotation")
    if spin_shape_angle_deg > config.spin_shape_max_deg:
        reasons.append("spin_shape_misaligned")

    is_disk = len(reasons) == 0
    status = "disk" if is_disk else ";".join(reasons)

    return {
        "is_disk": is_disk,
        "status": status,
        "nstar_ap": n_stars,
        "mstar_ap_msun": float(m_tot),
        "kappa_co": kappa_co,
        "c_over_a": c_over_a,
        "b_over_a": b_over_a,
        "counter_fraction": counter_fraction,
        "spin_shape_angle_deg": spin_shape_angle_deg,
        "spin_coherence": spin_coherence,
        "jhat_x": float(jhat[0]),
        "jhat_y": float(jhat[1]),
        "jhat_z": float(jhat[2]),
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Pipeline Orchestration
# ---------------------------------------------------------------------------

MORPHOLOGY_COLUMNS = [
    "subhalo_id", "snapshot", "is_disk", "status", "mstar_catalog_msun", "rhalf_kpc",
    "aperture_kpc", "nstar_ap", "mstar_ap_msun", "kappa_co", "c_over_a", "b_over_a",
    "counter_fraction", "spin_shape_angle_deg", "spin_coherence",
    "jhat_x", "jhat_y", "jhat_z", "elapsed_s", "utc"
]

DISK_ID_COLUMNS = [
    "subhalo_id", "snapshot", "kappa_co", "c_over_a", "b_over_a", "spin_shape_angle_deg",
    "mstar_catalog_msun", "rhalf_kpc"
]


def find_disks(
    simulation: str = "TNG100-1",
    snapshot: int = 39,
    base: Optional[str] = None,
    offsets_path: Optional[str] = None,
    min_stellar_mass: float = 1e9,
    min_rhalf_kpc: float = 0.8,
    min_stars: int = 500,
    aperture_rhalf: float = 2.0,
    output_dir: Optional[str] = None,
    limit: Optional[int] = None,
    resume: bool = True,
    verbose: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    """Programmatic API to find disk galaxies in a TNG simulation snapshot.

    Returns:
        (disk_list, all_measurements_list)
    """
    config = DiskSelectionConfig(
        simulation=simulation,
        snapshot=snapshot,
        base=base,
        offsets_path=offsets_path,
        min_stellar_mass=min_stellar_mass,
        min_rhalf_kpc=min_rhalf_kpc,
        min_stars=min_stars,
        aperture_rhalf=aperture_rhalf,
        output_dir=output_dir,
        resume=resume,
        verbose=verbose,
    )

    base_path, off_path = resolve_tng_paths(config.simulation, config.base, config.offsets_path)
    out_dir = Path(config.output_dir or f"{config.simulation.lower()}_disk_selection_snap{config.snapshot:03d}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"=== TNG Disk Selection: {config.simulation} Snapshot {config.snapshot} ===")
        print(f"Simulation base path: {base_path}")
        print(f"Output directory:     {out_dir}")
        print(f"Criteria: Mstar >= {config.min_stellar_mass:.1e} Msun, Rhalf >= {config.min_rhalf_kpc} kpc, min_stars >= {config.min_stars}")
        print(f"Disk gates: kappa_co >= {config.kappa_co_min}, c/a <= {config.ca_max}, b/a >= {config.ba_min}, spin-shape <= {config.spin_shape_max_deg} deg")

    loader = TNGDataLoader(base_path, config.snapshot, config.chunk_particles, off_path)

    # 1. Preselect from group catalog
    if verbose:
        print("Scanning group catalog for candidates meeting mass/resolution cuts...")
    candidates = loader.query_preselection(config)
    if verbose:
        print(f"Found {len(candidates)} subhalos passing initial catalog cuts.")

    if limit is not None and limit > 0:
        candidates = candidates[:limit]
        if verbose:
            print(f"Limiting execution to first {len(candidates)} candidates.")

    # 2. Setup output files & resume logic
    morph_path = out_dir / "morphology.csv"
    disk_id_path = out_dir / "disk_ids.csv"
    summary_path = out_dir / "summary.json"
    cfg_path = out_dir / "selection_configuration.json"

    # Save selection configuration
    cfg_data = asdict(config)
    cfg_data["resolved_base"] = str(base_path)
    cfg_data["resolved_offsets"] = str(loader.offset_path)
    cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n")

    completed_ids = set()
    if config.resume and morph_path.exists():
        with morph_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    completed_ids.add(int(row["subhalo_id"]))
                except (ValueError, KeyError):
                    pass
        if verbose and completed_ids:
            print(f"Resuming: found {len(completed_ids)} already completed subhalos in {morph_path.name}")

    # Prepare file handles
    write_morph_header = not morph_path.exists() or not config.resume
    write_disk_header = not disk_id_path.exists() or not config.resume
    file_mode = "a" if config.resume else "w"

    morph_handle = morph_path.open(file_mode, newline="", encoding="utf-8")
    disk_handle = disk_id_path.open(file_mode, newline="", encoding="utf-8")

    morph_writer = csv.DictWriter(morph_handle, fieldnames=MORPHOLOGY_COLUMNS)
    disk_writer = csv.DictWriter(disk_handle, fieldnames=DISK_ID_COLUMNS)

    if write_morph_header:
        morph_writer.writeheader()
        morph_handle.flush()
    if write_disk_header:
        disk_writer.writeheader()
        disk_handle.flush()

    disks_found = []
    all_results = []
    t_start = time.time()
    n_total = len(candidates)

    try:
        for idx, cand in enumerate(candidates, 1):
            sid = cand["subhalo_id"]
            if sid in completed_ids:
                continue

            t0 = time.perf_counter()
            meta = loader.get_subhalo_meta(sid)
            rhalf = meta["rhalf_kpc"]
            aperture = config.fixed_aperture_kpc if config.fixed_aperture_kpc else config.aperture_rhalf * rhalf

            # Stream true star particles
            pos_list, vel_list, mass_list = [], [], []
            for pos_b, vel_b, mass_b, real_b in loader.iter_star_particles(meta):
                if np.any(real_b):
                    pos_list.append(pos_b[real_b])
                    vel_list.append(vel_b[real_b])
                    mass_list.append(mass_b[real_b])

            if pos_list:
                pos_all = np.vstack(pos_list)
                vel_all = np.vstack(vel_list)
                mass_all = np.concatenate(mass_list)
                res = measure_disk_morphology(pos_all, vel_all, mass_all, aperture, config)
            else:
                res = {
                    "is_disk": False, "status": "no_true_stars", "nstar_ap": 0, "mstar_ap_msun": 0.0,
                    "kappa_co": None, "c_over_a": None, "b_over_a": None, "counter_fraction": None,
                    "spin_shape_angle_deg": None, "spin_coherence": None,
                    "jhat_x": None, "jhat_y": None, "jhat_z": None, "reasons": ["no_true_stars"]
                }

            elapsed = time.perf_counter() - t0
            now_utc = datetime.now(timezone.utc).isoformat()

            row = {
                "subhalo_id": sid,
                "snapshot": config.snapshot,
                "is_disk": res["is_disk"],
                "status": res["status"],
                "mstar_catalog_msun": cand["mstar_catalog_msun"],
                "rhalf_kpc": rhalf,
                "aperture_kpc": aperture,
                "nstar_ap": res["nstar_ap"],
                "mstar_ap_msun": res["mstar_ap_msun"],
                "kappa_co": res["kappa_co"],
                "c_over_a": res["c_over_a"],
                "b_over_a": res["b_over_a"],
                "counter_fraction": res["counter_fraction"],
                "spin_shape_angle_deg": res["spin_shape_angle_deg"],
                "spin_coherence": res["spin_coherence"],
                "jhat_x": res["jhat_x"],
                "jhat_y": res["jhat_y"],
                "jhat_z": res["jhat_z"],
                "elapsed_s": round(elapsed, 4),
                "utc": now_utc,
            }

            morph_writer.writerow(row)
            morph_handle.flush()
            os.fsync(morph_handle.fileno())

            if res["is_disk"]:
                disk_row = {
                    "subhalo_id": sid,
                    "snapshot": config.snapshot,
                    "kappa_co": res["kappa_co"],
                    "c_over_a": res["c_over_a"],
                    "b_over_a": res["b_over_a"],
                    "spin_shape_angle_deg": res["spin_shape_angle_deg"],
                    "mstar_catalog_msun": cand["mstar_catalog_msun"],
                    "rhalf_kpc": rhalf,
                }
                disk_writer.writerow(disk_row)
                disk_handle.flush()
                os.fsync(disk_handle.fileno())
                disks_found.append(disk_row)

            all_results.append(row)

            if verbose and (idx % 20 == 0 or idx == n_total or res["is_disk"]):
                tag = " [DISK]" if res["is_disk"] else ""
                kco_str = f"{res['kappa_co']:.3f}" if res['kappa_co'] is not None else "None"
                ca_str = f"{res['c_over_a']:.3f}" if res['c_over_a'] is not None else "None"
                print(f"[{idx}/{n_total}] Subhalo {sid:7d}: kappa_co={kco_str}, c/a={ca_str}, time={elapsed:.2f}s{tag}")

    finally:
        morph_handle.close()
        disk_handle.close()

    total_time = time.time() - t_start
    summary = {
        "simulation": config.simulation,
        "snapshot": config.snapshot,
        "candidates_preselected": n_total,
        "processed_this_run": len(all_results),
        "total_disks_identified": len(disks_found),
        "total_time_seconds": round(total_time, 2),
        "disk_ids_file": str(disk_id_path),
        "morphology_file": str(morph_path),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    if verbose:
        print("\n=== Selection Complete ===")
        print(f"Total processed: {len(all_results)} | Disks identified: {len(disks_found)}")
        print(f"Disk IDs written to:     {disk_id_path}")
        print(f"Full morphology catalog: {morph_path}")
        print(f"Total elapsed time:      {total_time:.1f}s")

    return disks_found, all_results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find disk galaxies in TNG100-1 / TNG50-1 for subsequent MGE analysis.")
    parser.add_argument("--simulation", default="TNG100-1", help="Simulation name (default: TNG100-1)")
    parser.add_argument("--snapshot", type=int, default=39, help="Snapshot number (default: 39 for z~1.53)")
    parser.add_argument("--base", default=None, help="Base path to simulation output (default: sims.TNG/<simulation>/output)")
    parser.add_argument("--offsets", default=None, help="Path to postprocessing offsets file")
    parser.add_argument("--min-stellar-mass", type=float, default=1e9, help="Min catalog stellar mass in Msun (default: 1e9)")
    parser.add_argument("--min-stars", type=int, default=500, help="Min star particles in catalog (default: 500)")
    parser.add_argument("--min-rhalf", type=float, default=0.8, help="Min 3D stellar half mass radius in physical kpc (default: 0.8)")
    parser.add_argument("--aperture-rhalf", type=float, default=2.0, help="Aperture radius in units of Rhalf (default: 2.0)")
    parser.add_argument("--fixed-aperture", type=float, default=None, help="Fixed aperture radius in physical kpc (overrides --aperture-rhalf)")
    parser.add_argument("--kappa-co-min", type=float, default=0.45, help="Min corotating kinetic energy fraction (default: 0.45)")
    parser.add_argument("--ca-max", type=float, default=0.50, help="Max inertia tensor c/a ratio (default: 0.50)")
    parser.add_argument("--ba-min", type=float, default=0.65, help="Min inertia tensor b/a ratio (default: 0.65)")
    parser.add_argument("--spin-shape-max", type=float, default=20.0, help="Max misalignment between spin and minor axis in deg (default: 20)")
    parser.add_argument("--output-dir", default=None, help="Directory to save output files")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N candidates")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Do not resume; overwrite existing catalogs")
    parser.set_defaults(resume=True)

    args = parser.parse_args(argv)

    try:
        find_disks(
            simulation=args.simulation,
            snapshot=args.snapshot,
            base=args.base,
            offsets_path=args.offsets,
            min_stellar_mass=args.min_stellar_mass,
            min_rhalf_kpc=args.min_rhalf,
            min_stars=args.min_stars,
            aperture_rhalf=args.aperture_rhalf,
            output_dir=args.output_dir,
            limit=args.limit,
            resume=args.resume,
            verbose=True,
        )
        return 0
    except Exception as e:
        print(f"Error during execution: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
