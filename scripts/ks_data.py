#!/usr/bin/env python

"""
Script for generating mock data to be read by Blacklight.

Magnetic-field convention
--------------------------
The magnetic field is constructed as contravariant coordinate components
in standard spherical Kerr-Schild coordinates

    x1 = r
    x2 = theta
    x3 = phi

The magnetic-field components written to the Athena++ file are therefore

    B1 = B^r
    B2 = B^theta
    B3 = B^phi

The magnetic-field magnitude used for plasma-beta normalization is the
spatial poloidal contraction

    B_pol^2 =
        gamma_rr B1^2
      + 2 gamma_rtheta B1 B2
      + gamma_thetatheta B2^2

where gamma_ij is the spatial metric in Kerr-Schild coordinates.

Only the poloidal field (B1, B2) is used for the beta normalization.

The black-hole spin is supplied through ``--spin`` and is used in the
spatial Kerr-Schild metric; the velocity prescription is left unchanged.
"""

import argparse
import numpy as np
from numba import njit, prange
from numba import set_num_threads, get_num_threads
import h5py
import time


set_num_threads(96)
print("Numba threads:", get_num_threads())

start = time.time()


# ============================================================
# Basic coordinate functions
# ============================================================

def spherical_radius(r):
    return r


def cylindrical_radius(r, th, cutoff_r_min):
    """
    Cylindrical radius used in the analytic density/B-field model.

    This is the Euclidean cylindrical radius

        R = r sin(theta)

    with a small radial regularization.
    """
    R = r[None, None, :] * np.sin(th[None, :, None])
    return np.sqrt(R * R + cutoff_r_min * cutoff_r_min)


# ============================================================
# Thermodynamics
# ============================================================

def compute_rho_pgas(r, th, kwargs):

    model = kwargs["model"]

    R = r[None, None, :]
    TH = th[None, :, None]

    r_isco = kwargs["r_isco"]
    gamma = kwargs["gamma"]

    if model == "bondi":

        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_bondi"]) * (
            0.5
            * (
                1.0
                - np.tanh(
                    (np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"])
                    / 0.04
                )
            )
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (
            -kwargs["rho_r_power_bondi"]
        )

        csound_isco = 0.1

        pgas_amp = (
            csound_isco**2
            / (gamma * (rho_isco**gamma))
            / rho_isco
        )

        pgas = pgas_amp * rho**gamma

    elif model == "simulation":

        rho = kwargs["rho_amp"] * R ** (
            -kwargs["rho_r_power_simulation"]
        ) * (
            0.5
            * (
                1.0
                - np.tanh(
                    (np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"])
                    / 0.04
                )
            )
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (
            -kwargs["rho_r_power_simulation"]
        )

        csound_isco = 0.1

        pgas_isco = (
            r_isco ** (-kwargs["pgas_r_power_simulation"])
            * (
                0.5
                * (
                    1.0
                    - np.tanh(
                        (0.0 - kwargs["pgas_th_scale"]) / 0.04
                    )
                )
            )
        )

        pgas_amp = (
            csound_isco**2
            / (gamma * pgas_isco)
            / rho_isco
        )

        pgas = (
            pgas_amp
            * R ** (-kwargs["pgas_r_power_simulation"])
            * (
                0.5
                * (
                    1.0
                    - np.tanh(
                        (np.abs(TH - np.pi / 2.0)
                         - kwargs["pgas_th_scale"])
                        / 0.04
                    )
                )
            )
        )

    elif model == "cdaf":

        p = kwargs["power_law_index"]

        rho = (
            kwargs["rho_amp"]
            * R ** (-p)
            * np.sin(TH) ** (2.0 / (gamma - 1.0) - p)
            * (
                0.5
                * (
                    1.0
                    - np.tanh(
                        (np.abs(TH - np.pi / 2.0)
                         - kwargs["rho_th_scale"])
                        / 0.04
                    )
                )
            )
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-p)

        csound_isco = 0.1

        pgas_isco = (
            r_isco ** (-p - 1.0)
            * np.sin(np.pi / 2.0) ** (
                2.0 / (gamma - 1.0) - p
            )
            * (
                0.5
                * (
                    1.0
                    - np.tanh(
                        (0.0 - kwargs["rho_th_scale"]) / 0.04
                    )
                )
            )
        )

        pgas_amp = (
            csound_isco**2
            / (gamma * pgas_isco)
            / rho_isco
        )

        pgas = (
            pgas_amp
            * R ** (-p - 1.0)
            * np.sin(TH) ** (2.0 / (gamma - 1.0) - p)
            * (
                0.5
                * (
                    1.0
                    - np.tanh(
                        (np.abs(TH - np.pi / 2.0)
                         - kwargs["rho_th_scale"])
                        / 0.04
                    )
                )
            )
        )

    else:
        raise ValueError(
            "Unknown model: choose from bondi, simulation, cdaf"
        )

    return rho, pgas


# ============================================================
# Velocity
# ============================================================

def compute_velocity(r, th, uph_amp, cutoff_r_min):

    R_cyl = cylindrical_radius(r, th, cutoff_r_min)

    uur = np.zeros_like(R_cyl)
    uuth = np.zeros_like(R_cyl)
    uuph = uph_amp * R_cyl**(-0.5)

    return uur, uuth, uuph


# ============================================================
# Schwarzschild Kerr-Schild metric
# ============================================================

def schwarzschild_ks_metric(r, th, M=1.0):
    """
    Schwarzschild metric in ingoing Kerr-Schild coordinates
    (t, r, theta, phi).

    Signature:
        (-,+,+,+)

    Non-zero covariant components are

        g_tt    = -(1 - 2M/r)
        g_tr    =  2M/r
        g_rr    =  1 + 2M/r
        g_thth  =  r^2
        g_phph  =  r^2 sin^2(theta)

    There are no r-theta or theta-phi spatial cross terms
    for a = 0.
    """

    R = r[None, None, :]
    TH = th[None, :, None]

    mu = 2.0 * M / R

    g_tt = -(1.0 - mu)
    g_tr = mu
    g_rr = 1.0 + mu

    g_rth = np.zeros_like(g_rr)
    g_rph = np.zeros_like(g_rr)

    g_thth = R**2
    g_thph = np.zeros_like(g_thth)

    g_phph = R**2 * np.sin(TH)**2

    g_tth = np.zeros_like(g_rr)
    g_tph = np.zeros_like(g_rr)

    return (
        g_tt,
        g_tr,
        g_tth,
        g_tph,
        g_rr,
        g_rth,
        g_rph,
        g_thth,
        g_thph,
        g_phph,
    )


# ============================================================
# Spatial metric in Kerr-Schild coordinates
# ============================================================

def compute_ks_spatial_metric(r, th, M=1.0, a=0.0):
    """
    Compute the spatial metric gamma_ij in standard spherical
    Kerr-Schild coordinates (r, theta, phi), for spin ``a``.

    """

    R = r[None, None, :]
    TH = th[None, :, None]

    a = float(a)
    if abs(a) > abs(M):
        raise ValueError("Kerr spin must satisfy |a| <= M.")

    sin_th = np.sin(TH)
    cos_th = np.cos(TH)
    sigma = R**2 + a**2 * cos_th**2
    denom = R**2 + a**2
    H = M * R / sigma
    ell_r = sigma / denom
    ell_phi = -a * sin_th**2

    # Flat oblate-spheroidal spatial metric plus 2 H l_i l_j.
    gamma_rr = sigma / denom + 2.0 * H * ell_r**2
    gamma_rtheta = np.zeros_like(gamma_rr)
    gamma_thetatheta = sigma
    gamma_thetaphi = np.zeros_like(gamma_thetatheta)
    gamma_phiphi = denom * sin_th**2 + 2.0 * H * ell_phi**2
    gamma_rph = 2.0 * H * ell_r * ell_phi

    return (
        gamma_rr,
        gamma_rtheta,
        gamma_rph,
        gamma_thetatheta,
        gamma_thetaphi,
        gamma_phiphi,
    )


# ============================================================
# Background magnetic field
# ============================================================

def compute_background_B(
    r,
    th,
    ph,
    B0,
    cutoff_r_min,
    Bph_no_flip=True,
    frac_B0=1.0,
):
    """
    Construct the analytic background field.

    The analytic field is first specified in spherical coordinate
    components (Br, Btheta, Bphi), with the same physical direction
    as in the original script.

    Returns:
        B1, B2, B3

    i.e. Kerr-Schild coordinate components ``(B^r, B^theta, B^phi)``.
    """

    TH = th[None, :, None]
    PH = ph[:, None, None]

    R_cyl = cylindrical_radius(
        r,
        th,
        cutoff_r_min,
    )

    bbz = B0 * R_cyl**(-2.0)

    # Analytic spherical-coordinate field
    #
    # These are coordinate components in (r, theta, phi).
    Br = np.cos(TH) * bbz * np.ones_like(PH)

    Btheta = (
        -np.sin(TH)
        * bbz
        * np.ones_like(PH)
    )

    Bphi = (
        bbz
        * np.ones_like(TH)
        * np.ones_like(PH)
    )

    if not Bph_no_flip:
        Bphi *= np.where(
            th > np.pi / 2.0,
            -1.0,
            1.0,
        )[None, :, None]

    Bphi *= frac_B0

    return Br, Btheta, Bphi


# ============================================================
# Loop magnetic field
# ============================================================

@njit(parallel=True)
def compute_loop_field_spherical_numba(
    r,
    th,
    ph,
    B0,
    Nloops,
    loop_xc,
    loop_yc,
    loop_zc,
    loop_L,
    k_norm,
):

    Nr = len(r)
    Nth = len(th)
    Nph = len(ph)

    a_phi = np.zeros(
        (Nph, Nth, Nr),
        dtype=np.float64,
    )

    eps = 1e-20

    for k in prange(Nph):

        phi = ph[k]

        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)

        for j in range(Nth):

            theta = th[j]

            sin_th = np.sin(theta)
            cos_th = np.cos(theta)

            for i in range(Nr):

                rr = r[i]

                x = (
                    rr
                    * sin_th
                    * cos_phi
                )

                y = (
                    rr
                    * sin_th
                    * sin_phi
                )

                z = rr * cos_th

                r_cyl = rr * sin_th

                val = 0.0

                for n in range(Nloops):

                    dx = x - loop_xc[n]
                    dy = y - loop_yc[n]
                    dz = z - loop_zc[n]

                    rc = np.sqrt(
                        dx * dx
                        + dy * dy
                        + dz * dz
                    )

                    r_cyl_loop = np.sqrt(
                        loop_xc[n] * loop_xc[n]
                        + loop_yc[n] * loop_yc[n]
                    )

                    if rc <= loop_L[n]:

                        diff = (
                            loop_L[n] - rc
                        )

                        if diff == 0.0:
                            diff = eps

                        An = (
                            rr
                            * diff
                            * np.exp(
                                1.0
                                - (
                                    loop_L[n]
                                    * loop_L[n]
                                    / (diff * diff)
                                )
                            )
                        )

                        val += (
                            k_norm
                            * B0
                            * An
                            / (r_cyl_loop**2)
                        )

                a_phi[k, j, i] = val

    # --------------------------------------------------------
    # Grid spacings
    # --------------------------------------------------------

    dr = np.empty_like(r)

    dr[0] = r[1] - r[0]
    dr[-1] = r[-1] - r[-2]

    for i in range(1, Nr - 1):
        dr[i] = 0.5 * (
            r[i + 1] - r[i - 1]
        )

    dth = np.empty_like(th)

    dth[0] = th[1] - th[0]
    dth[-1] = th[-1] - th[-2]

    for j in range(1, Nth - 1):
        dth[j] = 0.5 * (
            th[j + 1] - th[j - 1]
        )

    # --------------------------------------------------------
    # Spherical coordinate magnetic components
    # --------------------------------------------------------

    Br = np.zeros(
        (Nph, Nth, Nr),
        dtype=np.float64,
    )

    Btheta = np.zeros(
        (Nph, Nth, Nr),
        dtype=np.float64,
    )

    Bphi = np.zeros(
        (Nph, Nth, Nr),
        dtype=np.float64,
    )

    for k in prange(Nph):

        for j in range(Nth):

            sin_th = np.sin(th[j])

            for i in range(Nr):

                rr = r[i]

                # ------------------------------------------------
                # d(r A_phi) / dr
                # ------------------------------------------------

                if i == 0:

                    d_rA_dr = (
                        (
                            r[i + 1]
                            * a_phi[k, j, i + 1]
                        )
                        - (
                            r[i]
                            * a_phi[k, j, i]
                        )
                    ) / dr[i]

                elif i == Nr - 1:

                    d_rA_dr = (
                        (
                            r[i]
                            * a_phi[k, j, i]
                        )
                        - (
                            r[i - 1]
                            * a_phi[k, j, i - 1]
                        )
                    ) / dr[i]

                else:

                    d_rA_dr = (
                        (
                            r[i + 1]
                            * a_phi[k, j, i + 1]
                        )
                        - (
                            r[i - 1]
                            * a_phi[k, j, i - 1]
                        )
                    ) / (
                        2.0 * dr[i]
                    )

                # ------------------------------------------------
                # d(sin(theta) A_phi) / dtheta
                # ------------------------------------------------

                if j == 0:

                    val_p = (
                        np.sin(th[j + 1])
                        * a_phi[k, j + 1, i]
                    )

                    val_0 = (
                        sin_th
                        * a_phi[k, j, i]
                    )

                    d_sinA_dth = (
                        val_p - val_0
                    ) / dth[j]

                elif j == Nth - 1:

                    val_0 = (
                        sin_th
                        * a_phi[k, j, i]
                    )

                    val_m = (
                        np.sin(th[j - 1])
                        * a_phi[k, j - 1, i]
                    )

                    d_sinA_dth = (
                        val_0 - val_m
                    ) / dth[j]

                else:

                    val_p = (
                        np.sin(th[j + 1])
                        * a_phi[k, j + 1, i]
                    )

                    val_m = (
                        np.sin(th[j - 1])
                        * a_phi[k, j - 1, i]
                    )

                    d_sinA_dth = (
                        val_p - val_m
                    ) / (
                        2.0 * dth[j]
                    )

                denom = (
                    rr
                    * (sin_th + eps)
                )

                Br[k, j, i] = (
                    d_sinA_dth
                    / denom
                )

                Btheta[k, j, i] = (
                    -d_rA_dr
                    / rr**2
                )

                Bphi[k, j, i] = 0.0

    return Br, Btheta, Bphi


def compute_loop_field_numba(
    r,
    th,
    ph,
    B0,
    Nloops,
    loop_xc,
    loop_yc,
    loop_zc,
    loop_L,
    k_norm,
):
    """
    Construct loop field in Kerr-Schild coordinate components.
    """

    Br, Btheta, Bphi = compute_loop_field_spherical_numba(
        r,
        th,
        ph,
        B0,
        Nloops,
        loop_xc,
        loop_yc,
        loop_zc,
        loop_L,
        k_norm,
    )

    return Br, Btheta, Bphi


# ============================================================
# Poloidal magnetic-field magnitude
# ============================================================

def compute_Bpol_sq_ks(
    B1,
    B2,
    gamma_rr,
    gamma_rtheta,
    gamma_thetatheta,
):
    """
    Compute

        B_pol^2 =
        gamma_rr B1^2
          + 2 gamma_rtheta B1 B2
          + gamma_thetatheta B2^2

    in the Kerr-Schild coordinate basis.

    B3 is deliberately NOT included.
    """

    return (
        gamma_rr * B1**2
        + 2.0 * gamma_rtheta * B1 * B2
        + gamma_thetatheta * B2**2
    )


# ============================================================
# Beta normalization
# ============================================================

def normalize_beta(
    B1_bg,
    B2_bg,
    B1_raw,
    B2_raw,
    B3_raw,
    pgas,
    r,
    th,
    gamma_rr,
    gamma_rtheta,
    gamma_thetatheta,
    target_beta,
    r_beta,
    target_theta,
):
    """
    Normalize the magnetic field to a target plasma beta.

    IMPORTANT:

    The normalization B^2 is computed ONLY from the background
    poloidal field:

        B_pol^2 =
            gamma_rr B1_bg^2
          + 2 gamma_rtheta B1_bg B2_bg
          + gamma_thetatheta B2_bg^2

    at (r_beta, target_theta), averaged over phi.

    The resulting scalar normalization is then applied to the
    requested raw field.
    """

    i_th = np.argmin(
        np.abs(th - target_theta)
    )

    i_r = np.argmin(
        np.abs(r - r_beta)
    )

    # Pressure at reference point.
    #
    # pgas has shape (Nph, Nth, Nr)
    p_ref = pgas[
        0,
        i_th,
        i_r
    ]

    # Metric at reference theta/r.
    #
    # gamma_ij have shape (1, Nth, Nr)
    gamma_rr_ref = gamma_rr[
        0,
        i_th,
        i_r
    ]

    gamma_rtheta_ref = gamma_rtheta[
        0,
        i_th,
        i_r
    ]

    gamma_thetatheta_ref = gamma_thetatheta[
        0,
        i_th,
        i_r
    ]

    # Background poloidal B^2
    Bsq_bg = compute_Bpol_sq_ks(
        B1_bg,
        B2_bg,
        gamma_rr,
        gamma_rtheta,
        gamma_thetatheta,
    )

    Bsq_ref = np.mean(
        Bsq_bg[:, i_th, i_r]
    )

    if Bsq_ref <= 0.0:
        raise RuntimeError(
            "Reference background B_pol^2 is non-positive."
        )

    # In relativistic units:
    #
    # beta = 2 p / B^2
    #
    # Therefore
    #
    # B_target^2 = 2 p / beta
    #
    Bnorm = np.sqrt(
        2.0 * p_ref / target_beta
    ) / np.sqrt(Bsq_ref)

    return (
        Bnorm,
        Bnorm * B1_raw,
        Bnorm * B2_raw,
        Bnorm * B3_raw,
    )


# ============================================================
# Main
# ============================================================

def main(**kwargs):

    if kwargs["format"] != "athdf":
        raise RuntimeError(
            "This generator writes Athena++ athdf data in Kerr-Schild "
            "coordinates only."
        )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    lr_min = np.log(
        kwargs["r_min"]
    )

    lr_max = np.log(
        kwargs["r_max"]
    )

    lrf, dlr = np.linspace(
        lr_min,
        lr_max,
        kwargs["n_r"] + 1,
        retstep=True,
    )

    rf = np.exp(lrf)

    thf, dth = np.linspace(
        0.0,
        np.pi,
        kwargs["n_th"] + 1,
        retstep=True,
    )

    phf, dph = np.linspace(
        0.0,
        2.0 * np.pi,
        kwargs["n_ph"] + 1,
        retstep=True,
    )

    r = 0.5 * (
        rf[:-1] + rf[1:]
    )

    th = 0.5 * (
        thf[:-1] + thf[1:]
    )

    ph = 0.5 * (
        phf[:-1] + phf[1:]
    )

    # --------------------------------------------------------
    # Thermodynamics
    # --------------------------------------------------------

    rho, pgas = compute_rho_pgas(
        r,
        th,
        kwargs,
    )

    # --------------------------------------------------------
    # Velocity
    # --------------------------------------------------------

    uur, uuth, uuph = compute_velocity(
        r,
        th,
        kwargs["uph_amp"],
        kwargs["r_min"],
    )

    # --------------------------------------------------------
    # Metric
    # --------------------------------------------------------

    M = 1.0
    a = kwargs["spin"]
    (
        gamma_rr,
        gamma_rtheta,
        gamma_13,
        gamma_thetatheta,
        gamma_23,
        gamma_33,
    ) = compute_ks_spatial_metric(
        r,
        th,
        M=M,
        a=a,
    )

    # --------------------------------------------------------
    # Background magnetic field
    # --------------------------------------------------------

    B0 = 1.0

    B1_bg, B2_bg, B3_bg = compute_background_B(
        r,
        th,
        ph,
        B0,
        kwargs["r_min"],
        Bph_no_flip=kwargs["Bph_no_flip"],
    )

    # --------------------------------------------------------
    # Random magnetic loops
    # --------------------------------------------------------

    rng = np.random.default_rng(
        140998
    )

    rmin_loops = 1.0
    rmax_loops = 20.0

    th_min_loops = np.pi / 4.0
    th_max_loops = 3.0 * np.pi / 4.0

    ph_min_loops = 0.0
    ph_max_loops = 2.0 * np.pi

    u_r_loops = rng.uniform(
        0.0,
        1.0,
        kwargs["Nloops"],
    )

    loop_r = (
        rmin_loops**3
        + u_r_loops
        * (
            rmax_loops**3
            - rmin_loops**3
        )
    ) ** (1.0 / 3.0)

    u_th_loops = rng.uniform(
        np.cos(th_max_loops),
        np.cos(th_min_loops),
        kwargs["Nloops"],
    )

    loop_thc = np.arccos(
        u_th_loops
    )

    loop_phc = rng.uniform(
        ph_min_loops,
        ph_max_loops,
        kwargs["Nloops"],
    )

    loop_xc = (
        loop_r
        * np.sin(loop_thc)
        * np.cos(loop_phc)
    )

    loop_yc = (
        loop_r
        * np.sin(loop_thc)
        * np.sin(loop_phc)
    )

    loop_zc = (
        loop_r
        * np.cos(loop_thc)
    )

    loop_L = rng.uniform(
        3.0,
        3.01,
        kwargs["Nloops"],
    )

    # --------------------------------------------------------
    # Loop field in Kerr-Schild coordinate components
    # --------------------------------------------------------

    B1_loop, B2_loop, B3_loop = (
        compute_loop_field_numba(
            r,
            th,
            ph,
            B0,
            kwargs["Nloops"],
            loop_xc,
            loop_yc,
            loop_zc,
            loop_L,
            kwargs["k_norm"],
        )
    )

    # --------------------------------------------------------
    # Compare loop/background field strengths
    #
    # Use the same metric contraction here as well.
    # --------------------------------------------------------

    Bsq_bg = compute_Bpol_sq_ks(
        B1_bg,
        B2_bg,
        gamma_rr,
        gamma_rtheta,
        gamma_thetatheta,
    )

    Bsq_loop = compute_Bpol_sq_ks(
        B1_loop,
        B2_loop,
        gamma_rr,
        gamma_rtheta,
        gamma_thetatheta,
    )

    mask = Bsq_loop > 0.0

    if np.any(mask):

        ratio = np.sqrt(
            np.mean(
                Bsq_loop[mask]
                / Bsq_bg[mask]
            )
        )

    else:

        ratio = 1.0

    print(
        "Loop/background poloidal B ratio:",
        ratio,
    )

    # --------------------------------------------------------
    # Rescale loop field relative to background
    # --------------------------------------------------------

    B1_loop /= ratio
    B2_loop /= ratio
    B3_loop /= ratio

    # --------------------------------------------------------
    # Total field
    # --------------------------------------------------------

    B1 = B1_bg + B1_loop
    B2 = B2_bg + B2_loop
    B3 = B3_bg + B3_loop

    # --------------------------------------------------------
    # Beta normalization
    #
    # IMPORTANT:
    #
    # normalization field = BACKGROUND POLoidal field
    #
    # raw field being scaled = TOTAL field
    # --------------------------------------------------------

    (
        Bnorm,
        B1,
        B2,
        B3,
    ) = normalize_beta(
        B1_bg,
        B2_bg,
        B1,
        B2,
        B3,
        pgas,
        r,
        th,
        gamma_rr,
        gamma_rtheta,
        gamma_thetatheta,
        kwargs["target_beta"],
        kwargs["r_beta"],
        kwargs["target_theta"],
    )

    print(
        "Magnetic normalization:",
        Bnorm,
    )

    # --------------------------------------------------------
    # Final diagnostic
    # --------------------------------------------------------

    Bsq_total_pol = compute_Bpol_sq_ks(
        B1,
        B2,
        gamma_rr,
        gamma_rtheta,
        gamma_thetatheta,
    )

    i_th = np.argmin(
        np.abs(
            th - kwargs["target_theta"]
        )
    )

    i_r = np.argmin(
        np.abs(
            r - kwargs["r_beta"]
        )
    )

    beta_check = (
        2.0
        * pgas[:, i_th, i_r]
        / Bsq_total_pol[:, i_th, i_r]
    )

    print(
        "Mean beta at reference point:",
        np.mean(beta_check),
    )

    # ========================================================
    # ATHENA++ / ATHDF
    # ========================================================

    if kwargs["format"] == "athdf":

        with h5py.File(
            kwargs["filename"],
            "w",
        ) as f_out:

            f_out.attrs.create(
                "NumCycles",
                0,
                dtype=np.int32,
            )

            f_out.attrs.create(
                "Time",
                0.0,
                dtype=np.float32,
            )

            f_out.attrs.create(
                "Coordinates",
                "kerr-schild",
                dtype="|S11",
            )

            f_out.attrs.create(
                "RootGridX1",
                (
                    rf[0],
                    rf[-1],
                    (
                        rf[-1]
                        / rf[0]
                    ) ** (
                        1.0 / len(r)
                    ),
                ),
                dtype=np.float32,
            )

            f_out.attrs.create(
                "RootGridX2",
                (
                    thf[0],
                    thf[-1],
                    1.0,
                ),
                dtype=np.float32,
            )

            f_out.attrs.create(
                "RootGridX3",
                (
                    phf[0],
                    phf[-1],
                    1.0,
                ),
                dtype=np.float32,
            )

            f_out.attrs.create(
                "RootGridSize",
                (
                    len(r),
                    len(th),
                    len(ph),
                ),
                dtype=np.int32,
            )

            f_out.attrs.create(
                "NumMeshBlocks",
                1,
                dtype=np.int32,
            )

            f_out.attrs.create(
                "MeshBlockSize",
                (
                    len(r),
                    len(th),
                    len(ph),
                ),
                dtype=np.int32,
            )

            f_out.attrs.create(
                "MaxLevel",
                0,
                dtype=np.int32,
            )

            f_out.attrs.create(
                "NumVariables",
                [5, 3],
                dtype=np.int32,
            )

            f_out.attrs.create(
                "DatasetNames",
                ["prim", "B"],
                dtype="|S21",
            )

            f_out.attrs.create(
                "VariableNames",
                [
                    "rho",
                    "press",
                    "vel1",
                    "vel2",
                    "vel3",
                    "Bcc1",
                    "Bcc2",
                    "Bcc3",
                ],
                dtype="|S21",
            )

            f_out.create_dataset(
                "Levels",
                data=(0,),
                dtype=np.int32,
            )

            f_out.create_dataset(
                "LogicalLocations",
                data=(0, 0, 0),
                shape=(1, 3),
                dtype=np.int64,
            )

            f_out.create_dataset(
                "x1f",
                data=rf,
                shape=(1, len(rf)),
                dtype=np.float32,
            )

            f_out.create_dataset(
                "x2f",
                data=thf,
                shape=(1, len(thf)),
                dtype=np.float32,
            )

            f_out.create_dataset(
                "x3f",
                data=phf,
                shape=(1, len(phf)),
                dtype=np.float32,
            )

            f_out.create_dataset(
                "x1v",
                data=r,
                shape=(1, len(r)),
                dtype=np.float32,
            )

            f_out.create_dataset(
                "x2v",
                data=th,
                shape=(1, len(th)),
                dtype=np.float32,
            )

            f_out.create_dataset(
                "x3v",
                data=ph,
                shape=(1, len(ph)),
                dtype=np.float32,
            )

            f_out.create_dataset(
                "prim",
                shape=(
                    6,
                    1,
                    len(ph),
                    len(th),
                    len(r),
                ),
                dtype=np.float32,
            )

            f_out["prim"][0, 0, ...] = rho
            f_out["prim"][1, 0, ...] = pgas
            f_out["prim"][2, 0, ...] = uur
            f_out["prim"][3, 0, ...] = uuth
            f_out["prim"][4, 0, ...] = uuph

            f_out.create_dataset(
                "B",
                shape=(
                    3,
                    1,
                    len(ph),
                    len(th),
                    len(r),
                ),
                dtype=np.float32,
            )

            # B1/B2/B3 are already contravariant Kerr-Schild components.
            # Athena++ reads these values directly in the kerr-schild basis.
            f_out["B"][0, 0, ...] = B1
            f_out["B"][1, 0, ...] = B2
            f_out["B"][2, 0, ...] = B3

    # ========================================================
    # IHARM3D
    # ========================================================

    elif kwargs["format"] == "iharm3d":

        with h5py.File(
            kwargs["filename"],
            "w",
        ) as f_out:

            f_out.create_dataset(
                "header/version",
                data=("iharm-blacklight",),
                dtype="|S20",
            )

            f_out.create_dataset(
                "header/gam",
                data=kwargs["gamma_adi"],
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/tf",
                data=0.0,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/n1",
                data=len(r),
                dtype=np.int32,
            )

            f_out.create_dataset(
                "header/n2",
                data=len(th),
                dtype=np.int32,
            )

            f_out.create_dataset(
                "header/n3",
                data=len(ph),
                dtype=np.int32,
            )

            # ------------------------------------------------
            # MKS
            # ------------------------------------------------

            f_out.create_dataset(
                "header/metric",
                data=("MKS",),
                dtype="|S20",
            )

            f_out.create_dataset(
                "header/n_prim",
                data=8,
                dtype=np.int32,
            )

            f_out.create_dataset(
                "header/prim_names",
                data=(
                    "RHO",
                    "UU",
                    "U1",
                    "U2",
                    "U3",
                    "B1",
                    "B2",
                    "B3",
                ),
                dtype="|S20",
            )

            f_out.create_dataset(
                "header/has_electrons",
                data=0,
                dtype=np.int32,
            )

            f_out.create_dataset(
                "header/geom/dx1",
                data=dlr,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/dx2",
                data=dx2,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/dx3",
                data=dph,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/startx1",
                data=lrf[0],
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/startx2",
                data=x2f[0],
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/startx3",
                data=phf[0],
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/n_dim",
                data=4,
                dtype=np.int32,
            )

            r_hor = 2.0 * M

            f_out.create_dataset(
                "header/geom/mks/r_eh",
                data=r_hor,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/mks/r_in",
                data=rf[0],
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/mks/r_out",
                data=rf[-1],
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/mks/a",
                data=a,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "header/geom/mks/hslope",
                data=hslope,
                dtype=np.float64,
            )

            f_out.create_dataset(
                "t",
                data=0.0,
                dtype=np.float64,
            )

            # ------------------------------------------------
            # iharm primitive ordering
            #
            # B1,B2,B3 are MKS coordinate components.
            # ------------------------------------------------

            data = np.array(
                [
                    rho,
                    pgas,
                    uur,
                    uuth,
                    uuph,
                    B1,
                    B2,
                    B3,
                ],
                dtype=np.float32,
            ).transpose(
                1,
                2,
                3,
                0,
            )

            f_out.create_dataset(
                "prims",
                data=data,
                dtype=np.float32,
            )

    else:

        raise RuntimeError(
            "Only Athena++ athdf output in Kerr-Schild coordinates is supported."
        )


# ============================================================
# Command-line interface
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "filename",
        help="name of simulation data file to write",
    )

    parser.add_argument(
        "--format",
        default="athdf",
        choices=["athdf"],
        help="file format to write",
    )

    parser.add_argument(
        "--spin",
        type=float,
        default=0.0,
        help="Kerr spin parameter a/M (M=1; must satisfy |spin| <= 1)",
    )

    # --------------------------------------------------------
    # Radial grid
    # --------------------------------------------------------

    r_min = (
        2.0
        * 25.0 ** (-16.15 / 75.0)
    )

    r_max = (
        2.0
        * 25.0 ** (144.80 / 75.0)
    )

    parser.add_argument(
        "--r_min",
        type=float,
        default=r_min,
    )

    parser.add_argument(
        "--r_max",
        type=float,
        default=r_max,
    )

    parser.add_argument(
        "--n_r",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--n_th",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--n_ph",
        type=int,
        default=500,
    )

    # --------------------------------------------------------
    # Thermodynamics
    # --------------------------------------------------------

    parser.add_argument(
        "--model",
        type=str,
        default="simulation",
        choices=[
            "bondi",
            "simulation",
            "cdaf",
        ],
    )

    parser.add_argument(
        "--rho_amp",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--rho_r_power_bondi",
        type=float,
        default=1.5,
    )

    parser.add_argument(
        "--rho_r_power_simulation",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--rho_th_scale",
        type=float,
        default=np.pi / 4.0,
    )

    parser.add_argument(
        "--rho_floor",
        type=float,
        default=1.0e-8,
    )

    parser.add_argument(
        "--pgas_amp",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--pgas_r_power_simulation",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--pgas_th_scale",
        type=float,
        default=np.pi / 4.0,
    )

    parser.add_argument(
        "--pgas_floor",
        type=float,
        default=1.0e-9,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=4.0 / 3.0,
    )

    parser.add_argument(
        "--gamma_adi",
        type=float,
        default=13.0 / 9.0,
    )

    parser.add_argument(
        "--kappa",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--power_law_index",
        type=float,
        default=0.5,
    )

    # --------------------------------------------------------
    # ISCO / velocity
    # --------------------------------------------------------

    r_isco = 6.0

    parser.add_argument(
        "--r_isco",
        type=float,
        default=r_isco,
    )

    omega_isco = r_isco ** (-1.5)

    gamma_isco = (
        1.0
        - 2.0 / r_isco
        - r_isco**2 * omega_isco**2
    ) ** (-0.5)

    uph_r_power = 1.5

    uph_amp = (
        gamma_isco
        * omega_isco
        * r_isco**uph_r_power
    )

    parser.add_argument(
        "--uph_amp",
        type=float,
        default=uph_amp,
    )

    parser.add_argument(
        "--uph_r_power",
        type=float,
        default=uph_r_power,
    )

    parser.add_argument(
        "--uph_th_scale",
        type=float,
        default=np.pi / 4.0,
    )

    # --------------------------------------------------------
    # Magnetic field
    # --------------------------------------------------------

    parser.add_argument(
        "--Bph_amp",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--Bph_r_power",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--Bph_th_scale",
        type=float,
        default=np.pi / 4.0,
    )

    parser.add_argument(
        "--Bph_no_flip",
        action="store_true",
    )

    parser.add_argument(
        "--Bz_amp",
        type=float,
        default=0.02,
    )

    parser.add_argument(
        "--Bz_R_power",
        type=float,
        default=0.625,
    )

    # --------------------------------------------------------
    # Loops
    # --------------------------------------------------------

    parser.add_argument(
        "--Nloops",
        type=int,
        default=100000,
        help="number of magnetic loops",
    )

    parser.add_argument(
        "--k_norm",
        type=float,
        default=1.0,
        help="loop field normalization factor",
    )

    # --------------------------------------------------------
    # Beta normalization
    # --------------------------------------------------------

    parser.add_argument(
        "--target_beta",
        type=float,
        default=1.0,
        help="target plasma beta",
    )

    parser.add_argument(
        "--r_beta",
        type=float,
        default=10.0,
        help="radius for beta normalization",
    )

    parser.add_argument(
        "--target_theta",
        type=float,
        default=np.pi / 4.0,
        help="theta for beta normalization",
    )

    # --------------------------------------------------------
    # Cutoffs
    # --------------------------------------------------------

    parser.add_argument(
        "--cutoff_r_min",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--cutoff_r_max",
        type=float,
        default=500.0,
    )

    parser.add_argument(
        "--cutoff_th_min",
        type=float,
        default=np.pi / 16.0,
    )

    # --------------------------------------------------------
    # Perturbations
    # --------------------------------------------------------

    parser.add_argument(
        "--pot_rho_cutoff",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--pert_amp",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--pert_n_r",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--pert_n_th",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--pert_n_ph",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    main(**vars(args))

    end = time.time()

    print(
        "Total time:",
        end - start,
        "s",
    )
