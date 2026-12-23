#!/usr/bin/env python

"""
Script for generating mock data to be read by Blacklight.

Supported formats:
  - athena: Standard HDF5 (.athdf) format used by Athena++.
  - iharm3d: HDF5 format with most of the common iharm fields supplied.
  - harm3d: version of older Harm ascii/binary format without excessive duplicate information.
  - harm3d_ext: original version of harm3d, not supported by Blacklight but used by other
    ray-tracing codes.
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


def spherical_radius(r):
    return r


def cylindrical_radius(r, th, cutoff_r_min):
    R = r[None, None, :] * np.sin(th[None, :, None])
    return np.sqrt(R * R + cutoff_r_min * cutoff_r_min)


def compute_rho_pgas(r, th, kwargs):
    model = kwargs["model"]

    R = r[None, None, :]
    TH = th[None, :, None]

    r_isco = kwargs["r_isco"]
    gamma = kwargs["gamma"]

    if model == "bondi":
        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_bondi"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_bondi"])

        csound_isco = 0.1
        pgas_amp = csound_isco**2 / (gamma * (rho_isco**gamma)) / rho_isco
        pgas = pgas_amp * rho**gamma

    elif model == "simulation":
        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_simulation"])

        csound_isco = 0.1

        pgas_isco = r_isco ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["pgas_th_scale"]) / 0.04))
        )

        pgas_amp = csound_isco**2 / (gamma * pgas_isco) / rho_isco

        pgas = pgas_amp * R ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["pgas_th_scale"]) / 0.04))
        )

    elif model == "cdaf":
        p = kwargs["power_law_index"]

        rho = kwargs["rho_amp"] * R ** (-p) * np.sin(TH) ** (2 * (1 / (gamma - 1.0)) - p) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-p)

        csound_isco = 0.1

        pgas_isco = r_isco ** (-p - 1.0) * np.sin(np.pi / 2) ** (
            2 * (1 / (gamma - 1.0)) - p
        ) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["rho_th_scale"]) / 0.04))
        )

        pgas_amp = csound_isco**2 / (gamma * pgas_isco) / rho_isco

        pgas = pgas_amp * R ** (-p - 1.0) * np.sin(TH) ** (2 * (1 / (gamma - 1.0)) - p) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

    else:
        raise ValueError("Unknown model: choose from bondi, simulation, cdaf")

    return rho, pgas


def compute_velocity(r, th, uph_amp, cutoff_r_min):
    R_cyl = cylindrical_radius(r, th, cutoff_r_min)

    uur = np.zeros_like(R_cyl)
    uuth = np.zeros_like(R_cyl)
    uuph = uph_amp * R_cyl**(-0.5)

    return uur, uuth, uuph


def compute_background_B(r, th, ph, B0, cutoff_r_min, Bph_no_flip=True, frac_B0=0.0):
    TH = th[None, :, None]
    PH = ph[:, None, None]

    R_cyl = cylindrical_radius(r, th, cutoff_r_min)
    bbz = B0 * R_cyl**(-2.0)

    bbr = np.cos(TH) * bbz * np.ones_like(PH)
    bbth = -np.sin(TH) * bbz * np.ones_like(PH)
    bbph = bbz * np.ones_like(TH) * np.ones_like(PH)

    if not Bph_no_flip:
        bbph *= np.where(th > np.pi / 2.0, -1.0, 1.0)[None, :, None]

    return bbr, bbth, frac_B0 * bbph


@njit(parallel=True)
def compute_loop_field_numba(r, th, ph, B0, Nloops, loop_xc, loop_yc, loop_zc, loop_L, k_norms):
    Nr = len(r)
    Nth = len(th)
    Nph = len(ph)

    a_phi = np.zeros((Nph, Nth, Nr), dtype=np.float64)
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

                x = rr * sin_th * cos_phi
                y = rr * sin_th * sin_phi
                z = rr * cos_th
                r_cyl = rr * sin_th

                val = 0.0

                for n in range(Nloops):
                    dx = x - loop_xc[n]
                    dy = y - loop_yc[n]
                    dz = z - loop_zc[n]

                    rc = np.sqrt(dx * dx + dy * dy + dz * dz)

                    if rc <= loop_L[n]:
                        diff = loop_L[n] - rc
                        if diff == 0.0:
                            diff = eps

                        # Local compromise: one power less steep than 1/r_cyl^2.
                        An = rr * diff * np.exp(1.0 - (loop_L[n] * loop_L[n]) / (diff * diff))
                        val += k_norms[n] * B0 * An / (r_cyl + eps)

                a_phi[k, j, i] = val

    dr = np.empty_like(r)
    dr[0] = r[1] - r[0]
    dr[-1] = r[-1] - r[-2]
    for i in range(1, Nr - 1):
        dr[i] = 0.5 * (r[i + 1] - r[i - 1])

    dth = np.empty_like(th)
    dth[0] = th[1] - th[0]
    dth[-1] = th[-1] - th[-2]
    for i in range(1, Nth - 1):
        dth[i] = 0.5 * (th[i + 1] - th[i - 1])

    bbr = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    bbth = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    bbph = np.zeros((Nph, Nth, Nr), dtype=np.float64)

    for k in prange(Nph):
        for j in range(Nth):
            sin_th = np.sin(th[j])

            for i in range(Nr):
                rr = r[i]

                if i == 0:
                    d_rA_dr = ((r[i + 1] * a_phi[k, j, i + 1]) - (r[i] * a_phi[k, j, i])) / dr[i]
                elif i == Nr - 1:
                    d_rA_dr = ((r[i] * a_phi[k, j, i]) - (r[i - 1] * a_phi[k, j, i - 1])) / dr[i]
                else:
                    d_rA_dr = (
                        (r[i + 1] * a_phi[k, j, i + 1]) - (r[i - 1] * a_phi[k, j, i - 1])
                    ) / (2 * dr[i])

                if j == 0:
                    val_p = np.sin(th[j + 1]) * a_phi[k, j + 1, i]
                    val_0 = sin_th * a_phi[k, j, i]
                    d_sinA_dth = (val_p - val_0) / dth[j]
                elif j == Nth - 1:
                    val_0 = sin_th * a_phi[k, j, i]
                    val_m = np.sin(th[j - 1]) * a_phi[k, j - 1, i]
                    d_sinA_dth = (val_0 - val_m) / dth[j]
                else:
                    val_p = np.sin(th[j + 1]) * a_phi[k, j + 1, i]
                    val_m = np.sin(th[j - 1]) * a_phi[k, j - 1, i]
                    d_sinA_dth = (val_p - val_m) / (2 * dth[j])

                denom = rr * (sin_th + eps)
                bbr[k, j, i] = d_sinA_dth / denom
                bbth[k, j, i] = -d_rA_dr / rr

    return bbr, bbth, bbph


def compute_bsq_from_B(
    bbr, bbth, bbph,
    u_r, u_th, u_ph,
    ut, ur, uth, uph,
    g_tt, g_tr, g_tth, g_tph,
    g_rr, g_rth, g_rph,
    g_thth, g_thph, g_phph,
    r, th
):
    """
    Compute the GRMHD invariant b^2 = b^mu b_mu from primitive magnetic components.
    """
    bt = u_r * bbr + u_th * bbth + u_ph * bbph
    br = (bbr + bt * ur) / ut
    bth = (bbth + bt * uth) / ut
    bph = (bbph + bt * uph) / ut

    b_t = g_tt * bt + g_tr * br + g_tth * bth + g_tph * bph
    b_r = g_tr * bt + g_rr * br + g_rth * bth + g_rph * bph
    b_th = g_tth * bt + g_rth * br + g_thth * bth + g_thph * bph
    b_ph = g_tph * bt + g_rph * br + g_thph * bth + g_phph * bph

    b0 = bt
    b1 = br / r[None, None, :]
    b2 = bth / np.pi
    b3 = bph

    b_0 = b_t
    b_1 = b_r * r[None, None, :]
    b_2 = b_th * np.pi
    b_3 = b_ph

    return b_0 * b0 + b_1 * b1 + b_2 * b2 + b_3 * b3


def normalize_beta(bbr_raw, bbth_raw, bbph_raw, Bsq_raw, pgas, r, th, target_beta, r_beta, target_theta):
    i_th = np.argmin(np.abs(th - target_theta))
    i_r = np.argmin(np.abs(r - r_beta))

    p_ref = pgas[0, i_th, i_r]
    Bsq_ref = np.mean(Bsq_raw[:, i_th, i_r])
    Bnorm = np.sqrt(2.0 * p_ref / target_beta) / np.sqrt(Bsq_ref)

    return Bnorm, Bnorm * bbr_raw, Bnorm * bbth_raw, Bnorm * bbph_raw, Bnorm**2 * Bsq_raw


def primitive_Bmag(bbr, bbth, bbph):
    return np.sqrt(bbr * bbr + bbth * bbth + bbph * bbph)


def background_Bmag_at_point(r0, th0, B0, cutoff_r_min, Bph_no_flip=True):
    """
    Primitive magnetic-field magnitude of the background at a single point.
    Used only for per-loop normalization.
    """
    R_cyl = np.sqrt((r0 * np.sin(th0)) ** 2 + cutoff_r_min * cutoff_r_min)
    bbz = B0 * R_cyl**(-2.0)

    bbr = np.cos(th0) * bbz
    bbth = -np.sin(th0) * bbz
    bbph = bbz

    if not Bph_no_flip:
        bbph = -bbph if th0 > np.pi / 2.0 else bbph

    return np.sqrt(bbr * bbr + bbth * bbth + bbph * bbph)


def estimate_unit_loop_strength(loop_r, loop_th, loop_ph, loop_L, B0=1.0):
    """
    Estimate the primitive field magnitude produced by ONE loop with k_norm = 1
    at the loop center, using a tiny local stencil.
    """
    dr = max(1e-3 * loop_r, 1e-3)
    dth = 1e-3
    dph = 1e-3

    r_loc = np.array([max(loop_r - dr, 1e-6), loop_r, loop_r + dr], dtype=np.float64)
    th_loc = np.array([max(loop_th - dth, 1e-6), loop_th, min(loop_th + dth, np.pi - 1e-6)], dtype=np.float64)
    ph_loc = np.array([loop_ph - dph, loop_ph, loop_ph + dph], dtype=np.float64)

    loop_xc = np.array([loop_r * np.sin(loop_th) * np.cos(loop_ph)], dtype=np.float64)
    loop_yc = np.array([loop_r * np.sin(loop_th) * np.sin(loop_ph)], dtype=np.float64)
    loop_zc = np.array([loop_r * np.cos(loop_th)], dtype=np.float64)
    loop_L_arr = np.array([loop_L], dtype=np.float64)
    k_norms = np.array([1.0], dtype=np.float64)

    bbr, bbth, bbph = compute_loop_field_numba(
        r_loc, th_loc, ph_loc,
        B0, 1,
        loop_xc, loop_yc, loop_zc, loop_L_arr, k_norms
    )

    return np.sqrt(bbr[1, 1, 1] ** 2 + bbth[1, 1, 1] ** 2 + bbph[1, 1, 1] ** 2)


def compute_loop_k_norms(loop_r, loop_thc, loop_phc, loop_L, B0_bg, cutoff_r_min, target_ratio=1.0, Bph_no_flip=True):
    """
    Per-loop normalization so each loop has local strength ~ target_ratio * local background strength.
    """
    eps = 1e-30
    k_norms = np.empty(len(loop_r), dtype=np.float64)

    for n in range(len(loop_r)):
        Bbg_loc = background_Bmag_at_point(
            loop_r[n], loop_thc[n], B0_bg, cutoff_r_min, Bph_no_flip=Bph_no_flip
        )
        Bloop_unit_loc = estimate_unit_loop_strength(
            loop_r[n], loop_thc[n], loop_phc[n], loop_L[n], B0=1.0
        )
        k_norms[n] = target_ratio * Bbg_loc / (Bloop_unit_loc + eps)

    return k_norms


def main(**kwargs):
    lr_min = np.log(kwargs["r_min"])
    lr_max = np.log(kwargs["r_max"])
    lrf, dlr = np.linspace(lr_min, lr_max, kwargs["n_r"] + 1, retstep=True)
    rf = np.exp(lrf)
    thf, dth = np.linspace(0.0, np.pi, kwargs["n_th"] + 1, retstep=True)
    phf, dph = np.linspace(0.0, 2.0 * np.pi, kwargs["n_ph"] + 1, retstep=True)

    r = 0.5 * (rf[:-1] + rf[1:])
    th = 0.5 * (thf[:-1] + thf[1:])
    ph = 0.5 * (phf[:-1] + phf[1:])

    lr = np.log(r)
    x2f = thf / np.pi
    x2 = th / np.pi
    dx2 = dth / np.pi

    rho, pgas = compute_rho_pgas(r, th, kwargs)

    uur, uuth, uuph = compute_velocity(r, th, kwargs["uph_amp"], kwargs["r_min"])

    B0 = 1.0

    bbr_bg, bbth_bg, bbph_bg = compute_background_B(
        r, th, ph, B0, kwargs["r_min"], kwargs["Bph_no_flip"]
    )

    rng = np.random.default_rng(162738)
    rmin_loops, rmax_loops = 1.0, 40.0
    th_min_loops, th_max_loops = np.pi / 4, 3 * np.pi / 4
    ph_min_loops, ph_max_loops = 0.0, 2.0 * np.pi

    u_r_loops = rng.uniform(0.0, 1.0, kwargs["Nloops"])
    loop_r = (rmin_loops**3 + u_r_loops * (rmax_loops**3 - rmin_loops**3)) ** (1 / 3)

    u_th_loops = rng.uniform(np.cos(th_max_loops), np.cos(th_min_loops), kwargs["Nloops"])
    loop_thc = np.arccos(u_th_loops)

    loop_phc = rng.uniform(ph_min_loops, ph_max_loops, kwargs["Nloops"])

    loop_xc = loop_r * np.sin(loop_thc) * np.cos(loop_phc)
    loop_yc = loop_r * np.sin(loop_thc) * np.sin(loop_phc)
    loop_zc = loop_r * np.cos(loop_thc)

    loop_L = rng.uniform(1.0, 1.2, kwargs["Nloops"])

    # Per-loop normalization so each loop matches the background locally.
    k_norms = compute_loop_k_norms(
        loop_r, loop_thc, loop_phc, loop_L,
        B0_bg=1.0,
        cutoff_r_min=kwargs["r_min"],
        target_ratio=1.0,
        Bph_no_flip=kwargs["Bph_no_flip"]
    )

    bbr_loop, bbth_loop, bbph_loop = compute_loop_field_numba(
        r, th, ph, 1.0,
        kwargs["Nloops"],
        loop_xc, loop_yc, loop_zc, loop_L, k_norms
    )

    # Raw total primitive magnetic field
    bbr_raw = bbr_bg + bbr_loop
    bbth_raw = bbth_bg + bbth_loop
    bbph_raw = bbph_bg + bbph_loop

    # Metric
    r_hor = 2.0
    sigma = r[None, None, :] ** 2
    f = 2.0 * r[None, None, :] / sigma

    g_tt = -(1.0 - f)
    g_tr = f
    g_tth = 0.0
    g_tph = 0.0
    g_rr = 1.0 + f
    g_rth = 0.0
    g_rph = 0.0
    g_thth = sigma
    g_thph = 0.0
    g_phph = r[None, None, :] ** 2 * np.sin(th[None, :, None]) ** 2

    gtt = -(1.0 + f)
    gtr = f
    gtth = 0.0
    gtph = 0.0
    alpha = 1.0 / np.sqrt(-gtt)

    g00 = gtt
    g01 = gtr / r[None, None, :]
    g02 = gtth / np.pi
    g03 = gtph
    alpha_alt = 1.0 / np.sqrt(-g00)

    det_alt = sigma * np.sin(th[None, :, None]) * r[None, None, :] * np.pi

    # Thermodynamics
    ugas = pgas / (kwargs["gamma_adi"] - 1.0)
    kappa = pgas / rho ** kwargs["gamma_adi"]

    # Velocity in the metric
    uut = np.sqrt(
        1.0
        + g_rr * uur**2
        + 2.0 * g_rth * uur * uuth
        + 2.0 * g_rph * uur * uuph
        + g_thth * uuth**2
        + 2.0 * g_thph * uuth * uuph
        + g_phph * uuph**2
    )
    ut = uut / alpha
    ur = uur - alpha * uut * gtr
    uth = uuth - alpha * uut * gtth
    uph = uuph - alpha * uut * gtph

    u_t = g_tt * ut + g_tr * ur + g_tth * uth + g_tph * uph
    u_r = g_tr * ut + g_rr * ur + g_rth * uth + g_rph * uph
    u_th = g_tth * ut + g_rth * ur + g_thth * uth + g_thph * uph
    u_ph = g_tph * ut + g_rph * ur + g_thph * uth + g_phph * uph

    u0 = ut
    u1 = ur / r[None, None, :]
    u2 = uth / np.pi
    u3 = uph
    u_0 = u_t
    u_1 = u_r * r[None, None, :]
    u_2 = u_th * np.pi
    u_3 = u_ph

    uu0 = alpha_alt * u0
    uu1 = u1 + alpha_alt * uu0 * g01
    uu2 = u2 + alpha_alt * uu0 * g02
    uu3 = u3 + alpha_alt * uu0 * g03

    # Primitive magnetic components in the chosen basis
    bbr = bbr_raw
    bbth = bbth_raw
    bbph = bbph_raw

    # Proper GR invariant b^2 for the combined field
    Bsq = compute_bsq_from_B(
        bbr, bbth, bbph,
        u_r, u_th, u_ph,
        ut, ur, uth, uph,
        g_tt, g_tr, g_tth, g_tph,
        g_rr, g_rth, g_rph,
        g_thth, g_thph, g_phph,
        r, th
    )

    # Final beta normalization
    Bnorm, bbr, bbth, bbph, Bsq = normalize_beta(
        bbr, bbth, bbph, Bsq,
        pgas, r, th,
        kwargs["target_beta"], kwargs["r_beta"], kwargs["target_theta"]
    )

    # Recompute final Bsq after scaling for diagnostics/output consistency
    Bsq = compute_bsq_from_B(
        bbr, bbth, bbph,
        u_r, u_th, u_ph,
        ut, ur, uth, uph,
        g_tt, g_tr, g_tth, g_tph,
        g_rr, g_rth, g_rph,
        g_thth, g_thph, g_phph,
        r, th
    )

    # print("mean sqrt(Bsq_bg):", np.mean(np.sqrt(Bsq_bg)))
    # print("mean sqrt(Bsq_loop):", np.mean(np.sqrt(Bsq_loop)))
    # print("mean sqrt(Bsq_total):", np.mean(np.sqrt(Bsq)))
    # print("Bnorm:", Bnorm)

    if kwargs["format"] == "athdf":
        with h5py.File(kwargs["filename"], "w") as f_out:
            f_out.attrs.create("NumCycles", 0, dtype=np.int32)
            f_out.attrs.create("Time", 0.0, dtype=np.float32)
            f_out.attrs.create("Coordinates", "kerr-schild", dtype="|S11")
            f_out.attrs.create(
                "RootGridX1",
                (rf[0], rf[-1], (rf[-1] / rf[0]) ** (1.0 / len(r))),
                dtype=np.float32,
            )
            f_out.attrs.create("RootGridX2", (thf[0], thf[-1], 1.0), dtype=np.float32)
            f_out.attrs.create("RootGridX3", (phf[0], phf[-1], 1.0), dtype=np.float32)
            f_out.attrs.create("RootGridSize", (len(r), len(th), len(ph)), dtype=np.int32)
            f_out.attrs.create("NumMeshBlocks", 1, dtype=np.int32)
            f_out.attrs.create("MeshBlockSize", (len(r), len(th), len(ph)), dtype=np.int32)
            f_out.attrs.create("MaxLevel", 0, dtype=np.int32)
            f_out.attrs.create("NumVariables", [6, 3], dtype=np.int32)
            f_out.attrs.create("DatasetNames", ["prim", "B"], dtype="|S21")
            f_out.attrs.create(
                "VariableNames",
                ["rho", "press", "vel1", "vel2", "vel3", "Bsq", "Bcc1", "Bcc2", "Bcc3"],
                dtype="|S21",
            )

            f_out.create_dataset("Levels", data=(0,), dtype=np.int32)
            f_out.create_dataset("LogicalLocations", data=(0, 0, 0), shape=(1, 3), dtype=np.int64)
            f_out.create_dataset("x1f", data=rf, shape=(1, len(rf)), dtype=np.float32)
            f_out.create_dataset("x2f", data=thf, shape=(1, len(thf)), dtype=np.float32)
            f_out.create_dataset("x3f", data=phf, shape=(1, len(phf)), dtype=np.float32)
            f_out.create_dataset("x1v", data=r, shape=(1, len(r)), dtype=np.float32)
            f_out.create_dataset("x2v", data=th, shape=(1, len(th)), dtype=np.float32)
            f_out.create_dataset("x3v", data=ph, shape=(1, len(ph)), dtype=np.float32)

            f_out.create_dataset("prim", shape=(6, 1, len(ph), len(th), len(r)), dtype=np.float32)
            f_out["prim"][0, 0, ...] = rho
            f_out["prim"][1, 0, ...] = pgas
            f_out["prim"][2, 0, ...] = uur
            f_out["prim"][3, 0, ...] = uuth
            f_out["prim"][4, 0, ...] = uuph
            f_out["prim"][5, 0, ...] = Bsq

            f_out.create_dataset("B", shape=(3, 1, len(ph), len(th), len(r)), dtype=np.float32)
            f_out["B"][0, 0, ...] = bbr
            f_out["B"][1, 0, ...] = bbth
            f_out["B"][2, 0, ...] = bbph

    elif kwargs["format"] == "iharm3d":
        with h5py.File(kwargs["filename"], "w") as f_out:
            f_out.create_dataset("header/version", data=("iharm-blacklight",), dtype="|S20")
            f_out.create_dataset("header/gam", data=kwargs["gamma_adi"], dtype=np.float64)
            f_out.create_dataset("header/tf", data=0.0, dtype=np.float64)
            f_out.create_dataset("header/n1", data=len(r), dtype=np.int32)
            f_out.create_dataset("header/n2", data=len(th), dtype=np.int32)
            f_out.create_dataset("header/n3", data=len(ph), dtype=np.int32)
            f_out.create_dataset("header/metric", data=("MKS",), dtype="|S20")
            f_out.create_dataset("header/n_prim", data=8, dtype=np.int32)
            f_out.create_dataset("header/prim_names", data=("RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3"), dtype="|S20")
            f_out.create_dataset("header/has_electrons", data=0, dtype=np.int32)
            f_out.create_dataset("header/geom/dx1", data=dlr, dtype=np.float64)
            f_out.create_dataset("header/geom/dx2", data=dx2, dtype=np.float64)
            f_out.create_dataset("header/geom/dx3", data=dph, dtype=np.float64)
            f_out.create_dataset("header/geom/startx1", data=lrf[0], dtype=np.float64)
            f_out.create_dataset("header/geom/startx2", data=x2f[0], dtype=np.float64)
            f_out.create_dataset("header/geom/startx3", data=phf[0], dtype=np.float64)
            f_out.create_dataset("header/geom/n_dim", data=4, dtype=np.int32)
            f_out.create_dataset("header/geom/mks/r_eh", data=r_hor, dtype=np.float64)
            f_out.create_dataset("header/geom/mks/r_in", data=rf[0], dtype=np.float64)
            f_out.create_dataset("header/geom/mks/r_out", data=rf[-1], dtype=np.float64)
            f_out.create_dataset("header/geom/mks/a", data=0.0, dtype=np.float64)
            f_out.create_dataset("header/geom/mks/hslope", data=1.0, dtype=np.float64)
            f_out.create_dataset("t", data=0.0, dtype=np.float64)

            data = np.array(
                [rho, ugas, uur, uuth, uuph, bbr, bbth, bbph],
                dtype=np.float32
            ).transpose(1, 2, 3, 0)
            f_out.create_dataset("prims", data=data, dtype=np.float32)

    elif kwargs["format"] == "harm3d":
        with open(kwargs["filename"], "w") as f_out:
            f_out.write("0.0 ")
            f_out.write("{0} {1} {2} ".format(len(r), len(th), len(ph)))
            f_out.write("{0:24.16e} {1:24.16e} {2:24.16e} ".format(lrf[0], x2f[0], phf[0]))
            f_out.write("{0:24.16e} {1:24.16e} {2:24.16e} ".format(dlr, dx2, dph))
            f_out.write("0.0 ")
            f_out.write("{0:24.16e} ".format(kwargs["gamma_adi"]))
            f_out.write("{0:24.16e} ".format(rf[0]))
            f_out.write("1.0 ")
            f_out.write("8\n")

            bt = u_r * bbr + u_th * bbth + u_ph * bbph
            br = (bbr + bt * ur) / ut
            bth = (bbth + bt * uth) / ut
            bph = (bbph + bt * uph) / ut

            b0 = bt
            b1 = br / r[None, None, :]
            b2 = bth / np.pi
            b3 = bph

            data = []
            data.append(np.tile(lr[None, None, :], (len(ph), len(th), 1)))
            data.append(np.tile(x2[None, :, None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:, None, None], (1, len(th), len(r))))
            data.append(np.tile(r[None, None, :], (len(ph), len(th), 1)))
            data.append(np.tile(th[None, :, None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:, None, None], (1, len(th), len(r))))
            data.append(rho)
            data.append(ugas)
            data.append(u0)
            data.append(u1)
            data.append(u2)
            data.append(u3)
            data.append(b0)
            data.append(b1)
            data.append(b2)
            data.append(b3)
            data = np.array(data, dtype=np.float32).transpose()
            data.tofile(f_out)

    elif kwargs["format"] == "harm3d_ext":
        with open(kwargs["filename"], "w") as f_out:
            f_out.write("0.0 ")
            f_out.write("{0} {1} {2} ".format(len(r), len(th), len(ph)))
            f_out.write("{0:24.16e} {1:24.16e} {2:24.16e} ".format(lrf[0], x2f[0], phf[0]))
            f_out.write("{0:24.16e} {1:24.16e} {2:24.16e} ".format(dlr, dx2, dph))
            f_out.write("0.0 ")
            f_out.write("{0:24.16e} ".format(kwargs["gamma_adi"]))
            f_out.write("{0:24.16e} ".format(rf[0]))
            f_out.write("1.0 ")
            f_out.write("8\n")

            bt = u_r * bbr + u_th * bbth + u_ph * bbph
            br = (bbr + bt * ur) / ut
            bth = (bbth + bt * uth) / ut
            bph = (bbph + bt * uph) / ut

            b0 = bt
            b1 = br / r[None, None, :]
            b2 = bth / np.pi
            b3 = bph

            b_0 = g_tt * bt + g_tr * br + g_tth * bth + g_tph * bph
            b_1 = (g_tr * bt + g_rr * br + g_rth * bth + g_rph * bph) * r[None, None, :]
            b_2 = (g_tth * bt + g_rth * br + g_thth * bth + g_thph * bph) * np.pi
            b_3 = g_tph * bt + g_rph * br + g_thph * bth + g_phph * bph

            data = []
            data.append(np.tile(np.arange(len(r))[None, None, :], (len(ph), len(th), 1)))
            data.append(np.tile(np.arange(len(th))[None, :, None], (len(ph), 1, len(r))))
            data.append(np.tile(np.arange(len(ph))[:, None, None], (1, len(th), len(r))))
            data.append(np.tile(lr[None, None, :], (len(ph), len(th), 1)))
            data.append(np.tile(x2[None, :, None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:, None, None], (1, len(th), len(r))))
            data.append(np.tile(r[None, None, :], (len(ph), len(th), 1)))
            data.append(np.tile(th[None, :, None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:, None, None], (1, len(th), len(r))))
            data.append(rho)
            data.append(ugas)
            data.append(uu1)
            data.append(uu2)
            data.append(uu3)
            data.append(bbr)
            data.append(bbth)
            data.append(bbph)
            data.append(kappa)
            data.append(u0)
            data.append(u1)
            data.append(u2)
            data.append(u3)
            data.append(u_0)
            data.append(u_1)
            data.append(u_2)
            data.append(u_3)
            data.append(b0)
            data.append(b1)
            data.append(b2)
            data.append(b3)
            data.append(b_0)
            data.append(b_1)
            data.append(b_2)
            data.append(b_3)
            data.append(det_alt)
            data = np.array(data, dtype=np.float32).transpose()
            data.tofile(f_out)

    else:
        raise RuntimeError(f"Invalid format {kwargs['format']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("filename", help="name of simulation data file to write")
    parser.add_argument("--format", default="athdf", help="file format (athdf, iharm3d, harm3d, harm3d_ext) to write")

    r_min = 2.0 * 25.0 ** (-16.15 / 75.0)
    r_max = 2.0 * 25.0 ** (76.0 / 75.0)

    parser.add_argument("--r_min", type=float, default=r_min)
    parser.add_argument("--r_max", type=float, default=r_max)
    parser.add_argument("--n_r", type=int, default=1000)
    parser.add_argument("--n_th", type=int, default=500)
    parser.add_argument("--n_ph", type=int, default=500)

    parser.add_argument("--model", type=str, default="bondi", choices=["bondi", "simulation", "cdaf"])
    parser.add_argument("--rho_amp", type=float, default=1.0)
    parser.add_argument("--rho_r_power_bondi", type=float, default=1.5)
    parser.add_argument("--rho_r_power_simulation", type=float, default=1.0)

    parser.add_argument("--rho_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--rho_floor", type=float, default=1.0e-8)

    parser.add_argument("--pgas_amp", type=float, default=0.1)
    parser.add_argument("--pgas_r_power_simulation", type=float, default=2.0)
    parser.add_argument("--pgas_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--pgas_floor", type=float, default=1.0e-9)

    parser.add_argument("--gamma", type=float, default=4 / 3)
    parser.add_argument("--gamma_adi", type=float, default=13.0 / 9.0)
    parser.add_argument("--kappa", type=float, default=0.1)
    parser.add_argument("--power_law_index", type=float, default=0.5)

    r_isco = 6.0
    parser.add_argument("--r_isco", type=float, default=r_isco)

    omega_isco = r_isco ** -1.5
    gamma_isco = (1.0 - 2.0 / r_isco - r_isco**2 * omega_isco**2) ** -0.5
    uph_r_power = 1.5
    uph_amp = gamma_isco * omega_isco * r_isco**uph_r_power

    parser.add_argument("--uph_amp", type=float, default=uph_amp)
    parser.add_argument("--uph_r_power", type=float, default=uph_r_power)
    parser.add_argument("--uph_th_scale", type=float, default=np.pi / 4.0)

    parser.add_argument("--Bph_amp", type=float, default=0.2)
    parser.add_argument("--Bph_r_power", type=float, default=2.0)
    parser.add_argument("--Bph_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--Bph_no_flip", action="store_true")

    parser.add_argument("--Bz_amp", type=float, default=0.02)
    parser.add_argument("--Bz_R_power", type=float, default=0.625)

    parser.add_argument("--Nloops", type=int, default=1000, help="number of magnetic loops")
    parser.add_argument("--target_ratio", type=float, default=1.0, help="loop strength relative to local background")

    parser.add_argument("--target_beta", type=float, default=1.0, help="target plasma beta")
    parser.add_argument("--r_beta", type=float, default=10.0, help="radius for beta normalization")
    parser.add_argument("--target_theta", type=float, default=np.pi / 4.0, help="theta for beta normalization")

    parser.add_argument("--cutoff_r_min", type=float, default=2.0)
    parser.add_argument("--cutoff_r_max", type=float, default=500.0)
    parser.add_argument("--cutoff_th_min", type=float, default=np.pi / 16.0)

    parser.add_argument("--pot_rho_cutoff", type=float, default=0.2)
    parser.add_argument("--pert_amp", type=float, default=0.2)
    parser.add_argument("--pert_n_r", type=float, default=3.0)
    parser.add_argument("--pert_n_th", type=float, default=2.0)
    parser.add_argument("--pert_n_ph", type=int, default=4)

    args = parser.parse_args()
    main(**vars(args))

    end = time.time()
    print(f"Execution time: {end - start} seconds")