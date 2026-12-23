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

set_num_threads(96)
print("Numba threads:", get_num_threads())

import h5py
import time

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

    return uur, uuth, uuph*0.0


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

    return bbr, bbth/r[None,None,:] , frac_B0 * (bbph)/(r[None,None,:] * np.sin(TH))


@njit(parallel=True)
def compute_loop_field_numba(r, th, ph, B0, Nloops, loop_xc, loop_yc, loop_zc, loop_L, k_norm):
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
                    r_cyl_loop = np.sqrt(loop_xc[n] * loop_xc[n] + loop_yc[n] * loop_yc[n])

                    if rc <= loop_L[n]:
                        diff = loop_L[n] - rc
                        if diff == 0.0:
                            diff = eps

                        An = rr * diff * np.exp(1.0 - (loop_L[n] * loop_L[n]) / (diff * diff))
                        val += k_norm * B0 * An / (r_cyl_loop**2)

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
                bbth[k, j, i] = -d_rA_dr / rr **2
                bbph[k, j, i]=0.0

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


def normalize_beta(bbr, bbth, bbph, pgas, r, th, target_beta, r_beta, target_theta, cutoff_r_min):
    """
    Normalize the magnetic field so that beta matches the requested target at
    the closest grid point to (r_beta, target_theta).

    The previous implementation normalized using a background-only estimate and
    a derived loop/background ratio. That made the field strength sensitive to
    grid refinement. Using the actual total field at the reference point keeps
    the scaling stable as the resolution changes.
    """
    i_th = int(np.argmin(np.abs(th - target_theta)))
    i_r = int(np.argmin(np.abs(r - r_beta)))

    p_ref = pgas[0, i_th, i_r]
    Bsq_ref = np.mean(
        bbr[:, i_th, i_r] ** 2
        + r[i_r] ** 2 * bbth[:, i_th, i_r] ** 2
        + bbph[:, i_th, i_r] ** 2
    )
    if Bsq_ref <= 0.0:
        raise RuntimeError("Reference magnetic field strength is non-positive.")

    Bnorm = np.sqrt(2.0 * p_ref / target_beta) / np.sqrt(Bsq_ref)
    return Bnorm, Bnorm * bbr, Bnorm * bbth, Bnorm * bbph


def _window_with_halo(values, start, stop):
    """
    Extend a [start, stop) slice by one cell on each side when possible.

    The magnetic field generator uses centered differences, so the compute
    window needs at least two samples in the radial and polar directions.
    """
    compute_start = max(start - 1, 0)
    compute_stop = min(stop + 1, len(values))
    if compute_stop - compute_start < 2:
        raise RuntimeError("Need at least two samples to compute a block.")
    return values[compute_start:compute_stop], compute_start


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

    if kwargs["format"] == "athdf":
        n_block_r = kwargs["n_block_r"]
        n_block_th = kwargs["n_block_th"]
        n_block_ph = kwargs["n_block_ph"]

        if n_block_r <= 0 or n_block_th <= 0 or n_block_ph <= 0:
            raise RuntimeError("Block counts must be positive.")
        if kwargs["n_r"] % n_block_r != 0 or kwargs["n_th"] % n_block_th != 0 or kwargs["n_ph"] % n_block_ph != 0:
            raise RuntimeError("Grid sizes must be divisible by the number of blocks in each direction.")

        block_n_r = kwargs["n_r"] // n_block_r
        block_n_th = kwargs["n_th"] // n_block_th
        block_n_ph = kwargs["n_ph"] // n_block_ph
        num_blocks = n_block_r * n_block_th * n_block_ph

        rho_ref, pgas_ref = compute_rho_pgas(r, th, kwargs)

        B0 = 1.0
        rng = np.random.default_rng(140998)
        rmin_loops, rmax_loops = 1.0, 20.0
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
        loop_L = rng.uniform(2.0, 2.01, kwargs["Nloops"])

        i_th = int(np.argmin(np.abs(th - kwargs["target_theta"])))
        i_r = int(np.argmin(np.abs(r - kwargs["r_beta"])))
        r_ref, r_ref_start = _window_with_halo(r, i_r, i_r + 1)
        th_ref, th_ref_start = _window_with_halo(th, i_th, i_th + 1)
        bbr_bg_ref, bbth_bg_ref, bbph_bg_ref = compute_background_B(
            r_ref, th_ref, ph, B0, kwargs["r_min"], kwargs["Bph_no_flip"]
        )
        bbr_loop_ref, bbth_loop_ref, bbph_loop_ref = compute_loop_field_numba(
            r_ref,
            th_ref,
            ph,
            B0,
            kwargs["Nloops"],
            loop_xc,
            loop_yc,
            loop_zc,
            loop_L,
            kwargs["k_norm"],
        )
        ref_r_slice = i_r - r_ref_start
        ref_th_slice = i_th - th_ref_start
        bbr_ref = bbr_bg_ref + bbr_loop_ref
        bbth_ref = bbth_bg_ref + bbth_loop_ref
        bbph_ref = bbph_bg_ref + bbph_loop_ref
        Bsq_ref = np.mean(
            bbr_ref[:, ref_th_slice, ref_r_slice] ** 2
            + r[i_r] ** 2 * bbth_ref[:, ref_th_slice, ref_r_slice] ** 2
            + bbph_ref[:, ref_th_slice, ref_r_slice] ** 2
        )
        if Bsq_ref <= 0.0:
            raise RuntimeError("Reference magnetic field strength is non-positive.")
        Bnorm = np.sqrt(2.0 * pgas_ref[0, i_th, i_r] / kwargs["target_beta"]) / np.sqrt(Bsq_ref)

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
            f_out.attrs.create("NumMeshBlocks", num_blocks, dtype=np.int32)
            f_out.attrs.create("MeshBlockSize", (block_n_r, block_n_th, block_n_ph), dtype=np.int32)
            f_out.attrs.create("MaxLevel", 0, dtype=np.int32)
            f_out.attrs.create("NumVariables", [5, 3], dtype=np.int32)
            f_out.attrs.create("DatasetNames", ["prim", "B"], dtype="|S21")
            f_out.attrs.create(
                "VariableNames",
                ["rho", "press", "vel1", "vel2", "vel3", "Bcc1", "Bcc2", "Bcc3"],
                dtype="|S21",
            )

            levels = np.zeros(num_blocks, dtype=np.int32)
            locations = np.zeros((num_blocks, 3), dtype=np.int64)
            x1f_data = f_out.create_dataset("x1f", shape=(num_blocks, block_n_r + 1), dtype=np.float32)
            x2f_data = f_out.create_dataset("x2f", shape=(num_blocks, block_n_th + 1), dtype=np.float32)
            x3f_data = f_out.create_dataset("x3f", shape=(num_blocks, block_n_ph + 1), dtype=np.float32)
            x1v_data = f_out.create_dataset("x1v", shape=(num_blocks, block_n_r), dtype=np.float32)
            x2v_data = f_out.create_dataset("x2v", shape=(num_blocks, block_n_th), dtype=np.float32)
            x3v_data = f_out.create_dataset("x3v", shape=(num_blocks, block_n_ph), dtype=np.float32)
            prim_data = f_out.create_dataset(
                "prim", shape=(5, num_blocks, block_n_ph, block_n_th, block_n_r), dtype=np.float32
            )
            b_data = f_out.create_dataset(
                "B", shape=(3, num_blocks, block_n_ph, block_n_th, block_n_r), dtype=np.float32
            )

            block = 0
            for block_ph in range(n_block_ph):
                ph_start = block_ph * block_n_ph
                ph_stop = ph_start + block_n_ph
                ph_block = ph[ph_start:ph_stop]
                phf_block = phf[ph_start:ph_stop + 1]
                for block_th in range(n_block_th):
                    th_start = block_th * block_n_th
                    th_stop = th_start + block_n_th
                    th_block = th[th_start:th_stop]
                    thf_block = thf[th_start:th_stop + 1]
                    th_compute, th_compute_start = _window_with_halo(th, th_start, th_stop)
                    th_slice = slice(th_start - th_compute_start, th_start - th_compute_start + block_n_th)
                    for block_r in range(n_block_r):
                        r_start = block_r * block_n_r
                        r_stop = r_start + block_n_r
                        r_block = r[r_start:r_stop]
                        rf_block = rf[r_start:r_stop + 1]
                        r_compute, r_compute_start = _window_with_halo(r, r_start, r_stop)
                        r_slice = slice(r_start - r_compute_start, r_start - r_compute_start + block_n_r)

                        rho_block, pgas_block = compute_rho_pgas(r_compute, th_compute, kwargs)
                        uur_block, uuth_block, uuph_block = compute_velocity(
                            r_compute, th_compute, kwargs["uph_amp"], kwargs["r_min"]
                        )
                        bbr_bg_block, bbth_bg_block, bbph_bg_block = compute_background_B(
                            r_compute, th_compute, ph_block, B0, kwargs["r_min"], kwargs["Bph_no_flip"]
                        )
                        bbr_loop_block, bbth_loop_block, bbph_loop_block = compute_loop_field_numba(
                            r_compute,
                            th_compute,
                            ph_block,
                            B0,
                            kwargs["Nloops"],
                            loop_xc,
                            loop_yc,
                            loop_zc,
                            loop_L,
                            kwargs["k_norm"],
                        )

                        block_shape = (len(ph_block), len(th_compute), len(r_compute))
                        rho_block = np.broadcast_to(rho_block, block_shape)
                        pgas_block = np.broadcast_to(pgas_block, block_shape)
                        uur_block = np.broadcast_to(uur_block, block_shape)
                        uuth_block = np.broadcast_to(uuth_block, block_shape)
                        uuph_block = np.broadcast_to(uuph_block, block_shape)

                        bbr_block = Bnorm * (bbr_bg_block + bbr_loop_block)
                        bbth_block = Bnorm * (bbth_bg_block + bbth_loop_block)
                        bbph_block = Bnorm * (bbph_bg_block + bbph_loop_block)

                        levels[block] = 0
                        locations[block, :] = (block_r, block_th, block_ph)
                        x1f_data[block, :] = rf_block
                        x2f_data[block, :] = thf_block
                        x3f_data[block, :] = phf_block
                        x1v_data[block, :] = r_block
                        x2v_data[block, :] = th_block
                        x3v_data[block, :] = ph_block
                        prim_data[0, block, ...] = rho_block[:, th_slice, r_slice]
                        prim_data[1, block, ...] = pgas_block[:, th_slice, r_slice]
                        prim_data[2, block, ...] = uur_block[:, th_slice, r_slice]
                        prim_data[3, block, ...] = uuth_block[:, th_slice, r_slice]
                        prim_data[4, block, ...] = uuph_block[:, th_slice, r_slice]
                        b_data[0, block, ...] = bbr_block[:, th_slice, r_slice]
                        b_data[1, block, ...] = bbth_block[:, th_slice, r_slice]
                        b_data[2, block, ...] = bbph_block[:, th_slice, r_slice]
                        block += 1

            f_out.create_dataset("Levels", data=levels, dtype=np.int32)
            f_out.create_dataset("LogicalLocations", data=locations, dtype=np.int64)

        return

    rho, pgas = compute_rho_pgas(r, th, kwargs)

    # rho and pgas are independent of phi and are initially shaped
    # (1, Nth, Nr). Expand them to the full (Nph, Nth, Nr) grid
    # because the ATHDF block writer below slices all fields in phi.
    full_shape = (len(ph), len(th), len(r))
    rho = np.broadcast_to(rho, full_shape)
    pgas = np.broadcast_to(pgas, full_shape)

    uur, uuth, uuph = compute_velocity(r, th, kwargs["uph_amp"], kwargs["r_min"])

    # The velocity field is also independent of phi and is initially
    # shaped (1, Nth, Nr). Expand it to the full 3-D grid for ATHDF.
    uur = np.broadcast_to(uur, full_shape)
    uuth = np.broadcast_to(uuth, full_shape)
    uuph = np.broadcast_to(uuph, full_shape)

    B0 = 1.0

    bbr_bg, bbth_bg, bbph_bg = compute_background_B(
        r, th, ph, B0, kwargs["r_min"], kwargs["Bph_no_flip"]
    )

    rng = np.random.default_rng(140998)
    rmin_loops, rmax_loops = 1.0, 20.0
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


    loop_L = rng.uniform(2.0, 2.01, kwargs["Nloops"])

    bbr_loop, bbth_loop, bbph_loop = compute_loop_field_numba(
        r, th, ph, B0,
        kwargs["Nloops"],
        loop_xc, loop_yc, loop_zc, loop_L, kwargs["k_norm"]
    )


    bbr = bbr_bg + bbr_loop
    bbth = bbth_bg + bbth_loop
    bbph = bbph_bg + bbph_loop

    # Normalize the total field using the actual field value near the requested
    # reference point instead of a grid-sensitive loop/background ratio.
    Bnorm, bbr, bbth, bbph = normalize_beta(
        bbr, bbth, bbph, pgas, r, th,
        kwargs["target_beta"], kwargs["r_beta"], kwargs["target_theta"]
    )




    if kwargs["format"] == "athdf":
        n_block_r = kwargs["n_block_r"]
        n_block_th = kwargs["n_block_th"]
        n_block_ph = kwargs["n_block_ph"]

        if n_block_r <= 0 or n_block_th <= 0 or n_block_ph <= 0:
            raise RuntimeError("Block counts must be positive.")
        if kwargs["n_r"] % n_block_r != 0 or kwargs["n_th"] % n_block_th != 0 or kwargs["n_ph"] % n_block_ph != 0:
            raise RuntimeError("Grid sizes must be divisible by the number of blocks in each direction.")

        block_n_r = kwargs["n_r"] // n_block_r
        block_n_th = kwargs["n_th"] // n_block_th
        block_n_ph = kwargs["n_ph"] // n_block_ph
        num_blocks = n_block_r * n_block_th * n_block_ph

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
            f_out.attrs.create("NumMeshBlocks", num_blocks, dtype=np.int32)
            f_out.attrs.create("MeshBlockSize", (block_n_r, block_n_th, block_n_ph), dtype=np.int32)
            f_out.attrs.create("MaxLevel", 0, dtype=np.int32)
            f_out.attrs.create("NumVariables", [5, 3], dtype=np.int32)
            f_out.attrs.create("DatasetNames", ["prim", "B"], dtype="|S21")
            f_out.attrs.create(
                "VariableNames",
                ["rho", "press", "vel1", "vel2", "vel3", "Bcc1", "Bcc2", "Bcc3"],
                dtype="|S21",
            )

            levels = np.zeros(num_blocks, dtype=np.int32)
            locations = np.zeros((num_blocks, 3), dtype=np.int64)

            x1f_data = f_out.create_dataset("x1f", shape=(num_blocks, block_n_r + 1), dtype=np.float32)
            x2f_data = f_out.create_dataset("x2f", shape=(num_blocks, block_n_th + 1), dtype=np.float32)
            x3f_data = f_out.create_dataset("x3f", shape=(num_blocks, block_n_ph + 1), dtype=np.float32)
            x1v_data = f_out.create_dataset("x1v", shape=(num_blocks, block_n_r), dtype=np.float32)
            x2v_data = f_out.create_dataset("x2v", shape=(num_blocks, block_n_th), dtype=np.float32)
            x3v_data = f_out.create_dataset("x3v", shape=(num_blocks, block_n_ph), dtype=np.float32)
            prim_data = f_out.create_dataset(
                "prim",
                shape=(5, num_blocks, block_n_ph, block_n_th, block_n_r),
                dtype=np.float32,
            )

            b_data = f_out.create_dataset(
                "B",
                shape=(3, num_blocks, block_n_ph, block_n_th, block_n_r),
                dtype=np.float32,
            )

            block = 0
            for block_ph in range(n_block_ph):
                ph_start = block_ph * block_n_ph
                ph_stop = ph_start + block_n_ph
                ph_block = ph[ph_start:ph_stop]
                phf_block = phf[ph_start:ph_stop + 1]
                for block_th in range(n_block_th):
                    th_start = block_th * block_n_th
                    th_stop = th_start + block_n_th
                    th_block = th[th_start:th_stop]
                    thf_block = thf[th_start:th_stop + 1]
                    for block_r in range(n_block_r):
                        r_start = block_r * block_n_r
                        r_stop = r_start + block_n_r
                        r_block = r[r_start:r_stop]
                        rf_block = rf[r_start:r_stop + 1]

                        levels[block] = 0
                        locations[block, :] = (block_r, block_th, block_ph)
                        x1f_data[block, :] = rf_block
                        x2f_data[block, :] = thf_block
                        x3f_data[block, :] = phf_block
                        x1v_data[block, :] = r_block
                        x2v_data[block, :] = th_block
                        x3v_data[block, :] = ph_block
                        prim_data[0, block, ...] = rho[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        prim_data[1, block, ...] = pgas[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        prim_data[2, block, ...] = uur[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        prim_data[3, block, ...] = uuth[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        prim_data[4, block, ...] = uuph[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        # prim_data[5, block, ...] = Bsq[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        b_data[0, block, ...] = bbr[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        b_data[1, block, ...] = bbth[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        b_data[2, block, ...] = bbph[ph_start:ph_stop, th_start:th_stop, r_start:r_stop]
                        block += 1

            f_out.create_dataset("Levels", data=levels, dtype=np.int32)
            f_out.create_dataset("LogicalLocations", data=locations, dtype=np.int64)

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
                [rho, ugas, uu1, uu2, uu3, bb1, bb2, bb3],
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
            data.append(bb1)
            data.append(bb2)
            data.append(bb3)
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
    r_max = 2.0 * 25.0 ** (92.40 / 75.0)

    parser.add_argument("--r_min", type=float, default=r_min)
    parser.add_argument("--r_max", type=float, default=r_max)
    parser.add_argument("--n_r", type=int, default=1000)
    parser.add_argument("--n_th", type=int, default=1000)
    parser.add_argument("--n_ph", type=int, default=1000)
    parser.add_argument("--n_block_r", type=int, default=1)
    parser.add_argument("--n_block_th", type=int, default=1)
    parser.add_argument("--n_block_ph", type=int, default=1)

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
    parser.add_argument("--k_norm", type=float, default=1.0, help="loop field normalization factor")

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
