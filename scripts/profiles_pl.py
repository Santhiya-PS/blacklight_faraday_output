#!/usr/bin/env python3
"""Generate mock GRMHD-like data for Athena++ / Blacklight-style readers.

Supported formats:
  - athdf: Standard HDF5 (.athdf) format used by Athena++.
  - iharm3d: HDF5 format with common iharm fields.
  - harm3d: Older HARM-style binary format.
  - harm3d_ext: Extended HARM-style binary format.
"""

import argparse
import time

import h5py
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads


set_num_threads(96)
print("Numba threads:", get_num_threads())
start = time.time()


def cell_centers(min_edge, max_edge, n, log=False):
    if log:
        x_edges, dx = np.linspace(np.log(min_edge), np.log(max_edge), n + 1, retstep=True)
        edges = np.exp(x_edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return edges, centers, dx

    edges, dx = np.linspace(min_edge, max_edge, n + 1, retstep=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers, dx


def rt_broadcast(r, th):
    R = np.asarray(r, dtype=np.float64)[None, None, :]
    TH = np.asarray(th, dtype=np.float64)[None, :, None]
    return R, TH


def rtp_broadcast(r, th, ph):
    R, TH = rt_broadcast(r, th)
    PH = np.asarray(ph, dtype=np.float64)[:, None, None]
    return R, TH, PH


def cylindrical_radius(r, th):
    R, TH = rt_broadcast(r, th)
    return R * np.sin(TH)


def compute_rho_pgas(r, th, kwargs):
    model = kwargs["model"]
    R, TH = rt_broadcast(r, th)
    r_isco = kwargs["r_isco"]
    gamma = kwargs["gamma"]

    lat_gate = 0.5 * (1.0 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))

    if model == "bondi":
        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_bondi"]) * lat_gate
        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_bondi"])
        csound_isco = 0.1
        pgas_amp = csound_isco ** 2 / (gamma * (rho_isco ** gamma)) / rho_isco
        pgas = pgas_amp * rho ** gamma

    elif model == "simulation":
        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_simulation"]) * lat_gate
        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_simulation"])
        csound_isco = 0.1
        pgas_isco = r_isco ** (-kwargs["pgas_r_power_simulation"]) * 0.5 * (1.0 - np.tanh((0.0 - kwargs["pgas_th_scale"]) / 0.04))
        pgas_amp = csound_isco ** 2 / (gamma * pgas_isco) / rho_isco
        pgas = pgas_amp * R ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1.0 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["pgas_th_scale"]) / 0.04))
        )

    elif model == "cdaf":
        p = kwargs["power_law_index"]
        rho = kwargs["rho_amp"] * R ** (-p) * np.sin(TH) ** (2.0 * (1.0 / (gamma - 1.0)) - p) * lat_gate
        rho_isco = kwargs["rho_amp"] * r_isco ** (-p)
        csound_isco = 0.1
        pgas_isco = r_isco ** (-p - 1.0) * np.sin(np.pi / 2.0) ** (2.0 * (1.0 / (gamma - 1.0)) - p) * 0.5 * (1.0 - np.tanh((0.0 - kwargs["rho_th_scale"]) / 0.04))
        pgas_amp = csound_isco ** 2 / (gamma * pgas_isco) / rho_isco
        pgas = pgas_amp * R ** (-p - 1.0) * np.sin(TH) ** (2.0 * (1.0 / (gamma - 1.0)) - p) * lat_gate

    else:
        raise ValueError("Unknown model: choose from bondi, simulation, cdaf")

    return rho, pgas


def compute_velocity(r, th, uph_amp, cutoff_r_min):
    R_cyl = np.maximum(cylindrical_radius(r, th), cutoff_r_min)
    uur = np.zeros_like(R_cyl)
    uuth = np.zeros_like(R_cyl)
    uuph = uph_amp * R_cyl ** (-0.5)
    return uur, uuth, uuph


def compute_background_B(r, th, ph, B0, Bph_no_flip=True, cutoff_r_min=2.0):
    R, TH, PH = rtp_broadcast(r, th, ph)
    shape = (len(ph), len(th), len(r))

    R_cyl = np.maximum(R * np.sin(TH), cutoff_r_min)
    bbz = B0 * R_cyl ** (-2.0)

    bbr = np.broadcast_to(np.cos(TH) * bbz, shape).copy()
    bbth = np.broadcast_to(-np.sin(TH) * bbz, shape).copy()
    bbph = np.broadcast_to(bbz, shape).copy()

    if not Bph_no_flip:
        flip = np.where(np.asarray(th) > np.pi / 2.0, -1.0, 1.0)[None, :, None]
        bbph *= flip

    return bbr, bbth, bbph


@njit(parallel=True)
def compute_loop_field_numba(r, th, ph, B0, Nloops, k_norm, loop_xc, loop_yc, loop_zc, loop_L):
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
                        An = rr * diff * np.exp(1.0 - (loop_L[n] * loop_L[n]) / (diff * diff))
                        val += k_norm * B0 * An

                a_phi[k, j, i] = val

    dr = np.empty_like(r)
    dr[0] = r[1] - r[0]
    dr[-1] = r[-1] - r[-2]
    for i in range(1, Nr - 1):
        dr[i] = 0.5 * (r[i + 1] - r[i - 1])

    dth = np.empty_like(th)
    dth[0] = th[1] - th[0]
    dth[-1] = th[-1] - th[-2]
    for j in range(1, Nth - 1):
        dth[j] = 0.5 * (th[j + 1] - th[j - 1])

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
                    d_rA_dr = ((r[i + 1] * a_phi[k, j, i + 1]) - (r[i - 1] * a_phi[k, j, i - 1])) / (2.0 * dr[i])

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
                    d_sinA_dth = (val_p - val_m) / (2.0 * dth[j])

                denom = rr * (sin_th + 1e-12)
                bbr[k, j, i] = d_sinA_dth / denom
                bbth[k, j, i] = -d_rA_dr / rr

    return bbr, bbth, bbph


def normalize_beta(br_bg, bth_bg, bph_bg, bbr, bbth, bbph, pgas, r, th, target_beta, r_beta, target_theta):
    i_th = int(np.argmin(np.abs(th - target_theta)))
    i_r = int(np.argmin(np.abs(r - r_beta)))

    p_ref = float(pgas[0, i_th, i_r])
    b_ref_sq = float(br_bg[0, i_th, i_r] ** 2 + bth_bg[0, i_th, i_r] ** 2 + bph_bg[0, i_th, i_r] ** 2)

    if b_ref_sq <= 0.0:
        raise ValueError("Reference magnetic field magnitude is zero; cannot normalize beta.")

    Bnorm = np.sqrt(2.0 * p_ref / target_beta) / np.sqrt(b_ref_sq)
    return Bnorm * bbr, Bnorm * bbth, Bnorm * bbph





def main(**kwargs):
    rf, r, dlr = cell_centers(kwargs["r_min"], kwargs["r_max"], kwargs["n_r"], log=True)
    thf, th, dth = cell_centers(0.0, np.pi, kwargs["n_th"], log=False)
    phf, ph, dph = cell_centers(0.0, 2.0 * np.pi, kwargs["n_ph"], log=False)

    lr = np.log(r)
    lrf = np.log(rf)
    x2f = thf / np.pi
    x2 = th / np.pi
    dx2 = dth / np.pi

    rho, pgas = compute_rho_pgas(r, th, kwargs)
    uur, uuth, uuph = compute_velocity(r, th, kwargs["uph_amp"], kwargs["cutoff_r_min"])

    B0 = 1.0
    bbr_bg, bbth_bg, bbph_bg = compute_background_B(
        r,
        th,
        ph,
        B0,
        Bph_no_flip=kwargs["Bph_no_flip"],
        cutoff_r_min=kwargs["cutoff_r_min"],
    )

    bbr, bbth, bbph = normalize_beta(
        bbr_bg,
        bbth_bg,
        bbph_bg,
        bbr_bg,
        bbth_bg,
        bbph_bg,
        pgas,
        r,
        th,
        kwargs["target_beta"],
        kwargs["r_beta"],
        kwargs["target_theta"],
    )

    
    if kwargs["format"] == "athdf":
        with h5py.File(kwargs["filename"], "w") as f_out:
            f_out.attrs.create("NumCycles", 0, dtype=np.int32)
            f_out.attrs.create("Time", 0.0, dtype=np.float32)
            f_out.attrs.create("Coordinates", "kerr-schild", dtype="|S11")
            f_out.attrs.create("RootGridX1", (rf[0], rf[-1], (rf[-1] / rf[0]) ** (1.0 / len(r))), dtype=np.float32)
            f_out.attrs.create("RootGridX2", (thf[0], thf[-1], 1.0), dtype=np.float32)
            f_out.attrs.create("RootGridX3", (phf[0], phf[-1], 1.0), dtype=np.float32)
            f_out.attrs.create("RootGridSize", (len(r), len(th), len(ph)), dtype=np.int32)
            f_out.attrs.create("NumMeshBlocks", 1, dtype=np.int32)
            f_out.attrs.create("MeshBlockSize", (len(r), len(th), len(ph)), dtype=np.int32)
            f_out.attrs.create("MaxLevel", 0, dtype=np.int32)
            f_out.attrs.create("NumVariables", [5, 3], dtype=np.int32)
            f_out.attrs.create("DatasetNames", ["prim", "B"], dtype="|S21")
            f_out.attrs.create("VariableNames", ["rho", "press", "vel1", "vel2", "vel3", "Bcc1", "Bcc2", "Bcc3"], dtype="|S21")

            f_out.create_dataset("Levels", data=(0,), dtype=np.int32)
            f_out.create_dataset("LogicalLocations", data=(0, 0, 0), shape=(1, 3), dtype=np.int64)
            f_out.create_dataset("x1f", data=rf, shape=(1, len(rf)), dtype=np.float32)
            f_out.create_dataset("x2f", data=thf, shape=(1, len(thf)), dtype=np.float32)
            f_out.create_dataset("x3f", data=phf, shape=(1, len(phf)), dtype=np.float32)
            f_out.create_dataset("x1v", data=r, shape=(1, len(r)), dtype=np.float32)
            f_out.create_dataset("x2v", data=th, shape=(1, len(th)), dtype=np.float32)
            f_out.create_dataset("x3v", data=ph, shape=(1, len(ph)), dtype=np.float32)

            rho  = np.broadcast_to(rho,  (len(ph), len(th), len(r)))
            pgas = np.broadcast_to(pgas, (len(ph), len(th), len(r)))
            uur  = np.broadcast_to(uur,  (len(ph), len(th), len(r)))
            uuth = np.broadcast_to(uuth, (len(ph), len(th), len(r)))
            uuph = np.broadcast_to(uuph, (len(ph), len(th), len(r)))

            bbr  = np.broadcast_to(bbr,  (len(ph), len(th), len(r)))
            bbth = np.broadcast_to(bbth, (len(ph), len(th), len(r)))
            bbph = np.broadcast_to(bbph, (len(ph), len(th), len(r)))

            prim = f_out.create_dataset("prim", shape=(5, 1, len(ph), len(th), len(r)), dtype=np.float32)
            prim[0, 0, ...] = rho
            prim[1, 0, ...] = pgas
            prim[2, 0, ...] = uur
            prim[3, 0, ...] = uuth
            prim[4, 0, ...] = uuph

            B = f_out.create_dataset("B", shape=(3, 1, len(ph), len(th), len(r)), dtype=np.float32)
            B[0, 0, ...] = bbr
            B[1, 0, ...] = bbth
            B[2, 0, ...] = bbph

    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("filename", help="name of simulation data file to write")
    parser.add_argument("--format", default="athdf", help="file format (athdf, iharm3d, harm3d, harm3d_ext) to write")

    r_min = 2.0 * 25.0 ** (-1.0 / 75.0)
    r_max = 2.0 * 25.0 ** (76.0 / 75.0)

    parser.add_argument("--r_min", type=float, default=r_min)
    parser.add_argument("--r_max", type=float, default=r_max)
    parser.add_argument("--n_r", type=int, default=500)
    parser.add_argument("--n_th", type=int, default=500)
    parser.add_argument("--n_ph", type=int, default=1000)

    parser.add_argument("--model", type=str, default="simulation", choices=["bondi", "simulation", "cdaf"], help="density/pressure model")
    parser.add_argument("--rho_amp", type=float, default=1.0)
    parser.add_argument("--rho_r_power_bondi", type=float, default=1.5)
    parser.add_argument("--rho_r_power_simulation", type=float, default=1.0)
    parser.add_argument("--rho_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--rho_floor", type=float, default=1.0e-8)

    parser.add_argument("--pgas_amp", type=float, default=0.1, help="(unused if model uses polytropic normalization)")
    parser.add_argument("--pgas_r_power_simulation", type=float, default=2.0)
    parser.add_argument("--pgas_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--pgas_floor", type=float, default=1.0e-9)

    parser.add_argument("--gamma", type=float, default=4 / 3)
    parser.add_argument("--gamma_adi", type=float, default=13.0 / 9.0)
    parser.add_argument("--kappa", type=float, default=0.1)
    parser.add_argument("--power_law_index", type=float, default=0.5, help="power-law index for CDAF profile")

    r_isco = 6.0
    parser.add_argument("--r_isco", type=float, default=r_isco, help="ISCO radius for normalization")

    omega_isco = r_isco ** -1.5
    gamma_isco = (1.0 - 2.0 / r_isco - r_isco ** 2 * omega_isco ** 2) ** -0.5
    uph_r_power = 1.5
    uph_amp = gamma_isco * omega_isco * r_isco ** uph_r_power

    parser.add_argument("--uph_amp", type=float, default=uph_amp)
    parser.add_argument("--uph_r_power", type=float, default=uph_r_power)
    parser.add_argument("--uph_th_scale", type=float, default=np.pi / 4.0)

    parser.add_argument("--Bph_amp", type=float, default=0.2)
    parser.add_argument("--Bph_r_power", type=float, default=2.0)
    parser.add_argument("--Bph_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--Bph_no_flip", action="store_true")

    parser.add_argument("--Bz_amp", type=float, default=0.02)
    parser.add_argument("--Bz_R_power", type=float, default=0.625)

    parser.add_argument("--Nloops", type=int, default=10000, help="number of magnetic loops")
    parser.add_argument("--k_norm", type=float, default=5e-2, help="loop field normalization factor")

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
