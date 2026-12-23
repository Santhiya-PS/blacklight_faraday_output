#!/usr/bin/env python
"""
compute_dB_ratio.py
-------------------
Compute the volume-averaged loop-to-mean-field ratio delta_B/B for all
parameter combinations of the form:

    Bfull_f0p5_ratio{A}_size{B}_n{C}.athdf

    A in {1, 0p5, 0p25, 0p1}
    B in {0p5, 0p25, 0p1}
    C in {25k, 20k, 15k, 10k, 5k}

Three quantities are stored per file, computed only over the *emission region*:

    dB_B_vol    -- volume-weighted mean of sqrt(Bsq_loop / Bsq_bg)
    dB_B_energy -- sqrt(E_loop / E_bg) in the emission region
    f_loop      -- E_loop / (E_loop + E_bg) in the emission region

Emission region mask (both conditions must hold):
  1. Disk in theta: THETA_LO <= theta <= THETA_HI
  2. Density above threshold: rho >= DENSITY_FRAC * rho_peak
     where rho_peak is the maximum density across the entire file.
     Cells below the threshold are in the tenuous outer atmosphere or funnel
     and contribute negligible emission -- mirroring how Blacklight's
     sigma_cut excludes the magnetically dominated, low-density funnel.

Both Bsq_bg and Bsq_loop are stored pre-Bnorm, so Bnorm^2 cancels in all
ratios.

Volume element (Schwarzschild, a=0):
    dV = r^2 sin(theta) * dr * dtheta * dphi
r is log-spaced -> dr_i = r_i * 2 sinh(delta_ln_r / 2)  [exact]

Usage
-----
    python compute_dB_ratio.py --base_path /path/to/data --out delta_B_ratio.csv

Output
------
    CSV with columns: ratio, size, nloops, dB_B_vol, dB_B_energy, f_loop,
                      rho_peak, rho_threshold, n_cells_masked, filename
"""

import os
import itertools
import argparse
import h5py
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Parameter grid: filename label -> numeric value
# ---------------------------------------------------------------------------
RATIOS = {"1": 1.0,  "0p5": 0.5,  "0p25": 0.25, "0p1": 0.1}
SIZES  = {"0p5": 0.5, "0p25": 0.25, "0p1": 0.1}
NLOOPS = {"25k": 25000, "20k": 20000, "15k": 15000, "10k": 10000, "5k": 5000}


# ---------------------------------------------------------------------------
# Emission region mask parameters
# ---------------------------------------------------------------------------
# Disk opening angle in polar angle theta (from the north pole).
# equatorial plane is at theta = pi/2.
# [pi/3, 2pi/3] gives a half-opening of 30 deg from the equator.
THETA_LO = np.pi / 4.0          # 60 deg from N pole
THETA_HI = 2.0 * np.pi / 4.0   # 120 deg from N pole

# Density threshold: include cells where rho >= DENSITY_FRAC * rho_peak.
# The peak density is the global maximum of prim[0] in each file.
# Cells with rho below the threshold are tenuous outer atmosphere / funnel
# that produce negligible synchrotron emission.
# Typical value: 1e-3 (keep cells within ~3 decades of the peak density).
# Lower values include more of the outer low-density region.
# Higher values restrict to only the dense core.
DENSITY_FRAC = 1e-3


def build_dV(filepath):
    """
    Read the grid from one file and return (r, theta, dV).
    dV shape: (Nphi, Ntheta, Nr).
    All files share the same grid so this only needs to be called once.
    """
    with h5py.File(filepath, "r") as f:
        r     = f["x1v"][0].astype(np.float64)   # (Nr,)
        theta = f["x2v"][0].astype(np.float64)   # (Ntheta,)
        phi   = f["x3v"][0].astype(np.float64)   # (Nphi,)

    # r is log-spaced: dr_i = r_i * 2 sinh(delta_ln_r / 2)  -- exact
    dlnr = np.mean(np.diff(np.log(r)))
    dr   = r * 2.0 * np.sinh(dlnr / 2.0)

    dth = np.full_like(theta, np.mean(np.diff(theta)))
    dph = np.full_like(phi,   np.mean(np.diff(phi)))

    # dV[k, j, i] = r[i]^2 * sin(theta[j]) * dr[i] * dtheta * dphi
    dV = (
        r    [np.newaxis, np.newaxis, :]**2
      * np.sin(theta)[np.newaxis, :, np.newaxis]
      * dr   [np.newaxis, np.newaxis, :]
      * dth  [np.newaxis, :, np.newaxis]
      * dph  [:, np.newaxis, np.newaxis]
    )
    return r, theta, dV


def compute_ratio(filepath, theta, dV):
    """
    Load prim[0] (density), prim[5] (Bsq_bg), prim[6] (Bsq_loop) and return
    (dB_B_vol, dB_B_energy, f_loop, rho_peak, rho_threshold, n_cells)
    restricted to the disk emission region.

    Emission region = theta mask AND density above threshold.
    The density threshold adapts to each file's own peak density.
    """
    with h5py.File(filepath, "r") as f:
        rho      = f["prim"][0, 0].astype(np.float64)   # (Nphi, Ntheta, Nr)
        Bsq_bg   = f["prim"][5, 0].astype(np.float64)
        Bsq_loop = f["prim"][6, 0].astype(np.float64)

    # --- theta disk mask (shape broadcasts with fields) ---
    theta_mask = (theta >= THETA_LO) & (theta <= THETA_HI)   # (Ntheta,)
    theta_3d   = theta_mask[np.newaxis, :, np.newaxis]        # (1, Ntheta, 1)

    # --- density threshold mask ---
    rho_peak      = rho.max()
    rho_threshold = DENSITY_FRAC * rho_peak
    rho_mask      = rho >= rho_threshold                       # (Nphi, Ntheta, Nr)

    # --- combined emission region mask ---
    emission = theta_3d & rho_mask                            # (Nphi, Ntheta, Nr)

    # valid = emission region AND background field non-zero
    valid = emission & (Bsq_bg > 0.0)
    n_cells = int(valid.sum())

    # --- volume-weighted mean of local delta_B/B ---
    ratio_local = np.where(
        valid,
        np.sqrt(Bsq_loop / np.where(valid, Bsq_bg, 1.0)),
        np.nan,
    )
    w      = np.where(valid, dV, 0.0)
    dB_vol = np.nansum(ratio_local * w) / w.sum()

    # --- integrated energies over valid cells ---
    E_loop    = np.sum(Bsq_loop[valid] * dV[valid])
    E_bg      = np.sum(Bsq_bg  [valid] * dV[valid])
    dB_energy = np.sqrt(E_loop / E_bg)
    f_loop    = E_loop / (E_loop + E_bg)

    return dB_vol, dB_energy, f_loop, rho_peak, rho_threshold, n_cells


def main(base_path, out_csv):
    records  = []
    theta    = None
    dV       = None
    n_total  = len(RATIOS) * len(SIZES) * len(NLOOPS)

    print(f"Emission mask:")
    print(f"  theta  : [{np.degrees(THETA_LO):.1f}, {np.degrees(THETA_HI):.1f}] deg "
          f"(equator +/- {90 - np.degrees(THETA_LO):.1f} deg)")
    print(f"  density: rho >= {DENSITY_FRAC:.0e} * rho_peak  (per file)")
    print()

    for (rs, rv), (ss, sv), (ns, nv) in itertools.product(
            RATIOS.items(), SIZES.items(), NLOOPS.items()):

        fname = f"Bfull_f0p5_ratio{rs}_size{ss}_n{ns}.athdf"
        fpath = os.path.join(base_path, fname)

        if not os.path.exists(fpath):
            print(f"  MISSING  {fname}")
            continue

        # Build dV from the first available file (grid is shared across runs)
        if dV is None:
            r, theta, dV = build_dV(fpath)
            print(f"Grid from {fname}: shape={dV.shape}")
            print(f"  r     : [{r.min():.2f}, {r.max():.2f}] r_g  "
                  f"({r.size} radial cells)")
            print(f"  theta : [{np.degrees(theta.min()):.1f}, "
                  f"{np.degrees(theta.max()):.1f}] deg  ({theta.size} cells)")
            print()

        (dB_vol, dB_energy, f_loop,
         rho_peak, rho_threshold, n_cells) = compute_ratio(fpath, theta, dV)

        records.append({
            "ratio"        : rv,
            "size"         : sv,
            "nloops"       : nv,
            "dB_B_vol"     : dB_vol,
            "dB_B_energy"  : dB_energy,
            "f_loop"       : f_loop,
            "rho_peak"     : rho_peak,
            "rho_threshold": rho_threshold,
            "n_cells_masked": n_cells,
            "filename"     : fname,
        })
        print(f"  {fname}  ->  "
              f"dB_vol={dB_vol:.4f}  dB_energy={dB_energy:.4f}  "
              f"f_loop={f_loop:.4f}  "
              f"rho_peak={rho_peak:.3e}  ncells={n_cells}")

    if not records:
        print("No files found. Check --base_path and filename pattern.")
        return

    df = (pd.DataFrame(records)
            .sort_values(["ratio", "size", "nloops"])
            .reset_index(drop=True))

    df.to_csv(out_csv, index=False)
    print(f"\n{len(df)}/{n_total} files processed  ->  {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                 formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--base_path",
        default="/mnt/home/sparamasivan/ceph/data/corrected/Bondi/rmax_l10",
        help="Directory containing the .athdf files",
    )
    parser.add_argument(
        "--out",
        default="delta_B_ratio.csv",
        help="Output CSV file path (default: delta_B_ratio.csv)",
    )
    args = parser.parse_args()
    main(args.base_path, args.out)