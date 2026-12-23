#!/usr/bin/env python
"""
compute_LP.py
-------------
Compute the integrated linear polarisation fraction (LP_integrated) for all
parameter combinations of the form:

    Bfull_f0p5_ratio{A}_size{B}_n{C}_163.npz

    A in {1, 0p5, 0p25, 0p1}
    B in {0p5, 0p25, 0p1}
    C in {25k, 20k, 15k, 10k, 5k}

What is computed
----------------
From the Blacklight ray-tracing output (.npz files), the Stokes parameters
I, Q, U are loaded at frequency index 0 (frequency_num=1 in the notebook).

A Gaussian beam of FWHM = 10 microarcseconds is applied to I, Q, U before
computing the integrated LP fraction:

    LP_integrated = Σ sqrt(Q² + U²) / Σ I       (sum over all pixels, post-blur)
    LP_net        = sqrt( (Σ Q)² + (Σ U)² ) / Σ I

The pixel size in microarcseconds is derived from the image width and the
black-hole mass / distance (M87 values used: mass=6.5e9 Msun, d=16.8 Mpc).

Usage
-----
    python compute_LP.py --base_path /path/to/npz/files --out LP_integrated.csv

Output
------
    CSV with columns: ratio, size, nloops, LP_integrated, LP_net, filename
"""

import os
import itertools
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# Physical constants  (same as plot_image.ipynb)
# ---------------------------------------------------------------------------
c        = 2.99792458e10          # cm/s
gg_msun  = 1.32712440018e26       # G * M_sun  [cm^3 s^-2]
pc       = 9.69394202136e18 / np.pi  # cm / parsec
muas     = np.pi / 180.0 / 60.0 / 60.0 / 1.0e6   # radians per microarcsecond

# M87 black hole parameters (used in the notebook)
MASS_MSUN = 6.5e9    # solar masses
DISTANCE_PC = 1.68e7  # parsecs  (16.8 Mpc)

# Gaussian beam FWHM requested by user
BLUR_FWHM_MUAS = 15.0   # microarcseconds

# Frequency slice to use (frequency_num=1 in notebook  =>  index 0)
FREQ_IDX = 0

# ---------------------------------------------------------------------------
# Parameter grid: filename label -> numeric value
# ---------------------------------------------------------------------------
RATIOS = {"1": 1.0,  "0p5": 0.5,  "0p25": 0.25, "0p1": 0.1}
SIZES  = {"0p5": 0.5, "0p25": 0.25, "0p1": 0.1}
NLOOPS = {"25k": 25000, "20k": 20000, "15k": 15000, "10k": 10000, "5k": 5000}


# ---------------------------------------------------------------------------
# Helper functions  (ported from plot_image.ipynb)
# ---------------------------------------------------------------------------

def pixel_size_muas(width, mass, distance, npix):
    """
    Angular size of one pixel in microarcseconds.

    Parameters
    ----------
    width    : image half-width in gravitational radii (from npz['width'])
    mass     : black hole mass in solar masses
    distance : observer distance in parsecs
    npix     : number of pixels along one axis
    """
    rg = gg_msun * mass / c**2          # gravitational radius in cm
    # full angular diameter = 2 * arctan( (width/2 * rg) / (distance * pc) )
    return 2.0 * np.arctan(0.5 * width * rg / (distance * pc)) / muas / npix


def blur_image(X, fwhm_muas, pix_muas):
    """
    Apply a Gaussian blur of FWHM = fwhm_muas [μas] to image X.
    NaNs are replaced with zero before blurring (boundary is zero-padded).
    """
    sigma_pix = fwhm_muas / (2.0 * np.sqrt(2.0 * np.log(2.0))) / pix_muas
    # If X is 3-D (freq, ny, nx), blur only the spatial axes
    sigma = (0.0, sigma_pix, sigma_pix) if X.ndim == 3 else sigma_pix
    return gaussian_filter(np.nan_to_num(X), sigma, mode='constant', cval=0.0)


def compute_LP(filepath, blur_fwhm_muas=BLUR_FWHM_MUAS,
               mass=MASS_MSUN, distance=DISTANCE_PC, freq_idx=FREQ_IDX):
    """
    Load Stokes I, Q, U from a Blacklight .npz file, apply Gaussian blur,
    and return (LP_integrated, LP_net).

    LP_integrated = Σ sqrt(Q² + U²) / Σ I   [image-integrated LP fraction]
    LP_net        = sqrt( (Σ Q)² + (Σ U)² ) / Σ I   [net vector LP]
    """
    with np.load(filepath) as f:
        I_raw = f['I_nu'][:]
        Q_raw = f['Q_nu'][:]
        U_raw = f['U_nu'][:]
        width = float(f['width'][0])       # image width in gravitational radii
        # Use mass from file if available, else fall back to argument
        if 'mass_msun' in f:
            mass = float(f['mass_msun'][0])

    # Select frequency slice if data is 3-D  (freq, ny, nx)
    if I_raw.ndim == 3:
        I_raw = I_raw[freq_idx]
        Q_raw = Q_raw[freq_idx]
        U_raw = U_raw[freq_idx]

    # Pixel angular size [μas]  — needed for sigma in Gaussian blur
    npix     = I_raw.shape[-1]
    pix_muas = pixel_size_muas(width, mass, distance, npix)

    # Apply Gaussian beam convolution
    I = blur_image(I_raw, blur_fwhm_muas, pix_muas)
    Q = blur_image(Q_raw, blur_fwhm_muas, pix_muas)
    U = blur_image(U_raw, blur_fwhm_muas, pix_muas)

    # Integrated LP fraction  (nansum so any residual NaNs are skipped)
    LP_integrated = np.nansum(np.sqrt(Q**2 + U**2)) / np.nansum(I)

    # Net LP: vector-sum of Q and U before dividing by total intensity
    LP_net = np.sqrt(np.nansum(Q)**2 + np.nansum(U)**2) / np.nansum(I)

    return LP_integrated, LP_net


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(base_path, out_csv):
    records = []
    n_total = len(RATIOS) * len(SIZES) * len(NLOOPS)

    for (rs, rv), (ss, sv), (ns, nv) in itertools.product(
            RATIOS.items(), SIZES.items(), NLOOPS.items()):

        fname = f"Bfull_f0p5_ratio{rs}_size{ss}_n{ns}_163.npz"
        fpath = os.path.join(base_path, fname)

        if not os.path.exists(fpath):
            print(f"  MISSING  {fname}")
            continue

        LP_int, LP_net = compute_LP(fpath)

        records.append({
            "ratio"        : rv,
            "size"         : sv,
            "nloops"       : nv,
            "LP_integrated": LP_int,
            "LP_net"       : LP_net,
            "filename"     : fname,
        })
        print(f"  {fname}  ->  LP_integrated={LP_int:.6f}  LP_net={LP_net:.6f}")

    if not records:
        print("No files found. Check base_path and filename pattern.")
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
        default="/mnt/home/sparamasivan/ceph/output/corrected_randomloops/Bondi/rmax_l10",
        help="Directory containing the .npz files",
    )
    parser.add_argument(
        "--out",
        default="LP_integrated.csv",
        help="Output CSV file path (default: LP_integrated_blur20.csv)",
    )
    args = parser.parse_args()
    main(args.base_path, args.out)