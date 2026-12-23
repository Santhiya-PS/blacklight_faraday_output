#!/usr/bin/env python

"""
Script for generating mock data to be read by Blacklight (Athena++ .athdf format).

  - Density / pressure : bondi, simulation, cdaf (as in the loop-field script) + simple.
  - Velocity           : purely azimuthal normal-frame velocity u~^phi with SKS metric
                         correction (as in the loop-field script).
  - Magnetic field     : isotropic Gaussian random field, drawn in Cartesian components,
                         rotated to the orthonormal spherical frame and then converted to
                         contravariant spherical Kerr-Schild (SKS) components B^i with an
                         orthonormal triad of the SKS spatial metric.
  - Normalisation      : field scaled to a target plasma beta = 2 p / B^2 at
                         (r_beta, target_theta), with B^2 = gamma_ij B^i B^j averaged over phi.
  - No mean (background) field.
"""

import argparse
import time

import h5py
import numpy as np

start = time.time()


# ------------------------------------------------------------------------------------------
# Density and pressure
# ------------------------------------------------------------------------------------------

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

        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_bondi"]) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["rho_th_scale"]) / 0.04))
        )

        csound_isco = 0.33
        pgas_amp = (csound_isco**2 * rho_isco) / (gamma * (rho_isco**gamma))
        pgas = pgas_amp * rho**gamma

    elif model == "simulation":
        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["rho_th_scale"]) / 0.04))
        )

        csound_isco = 0.33

        pgas_isco = r_isco ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["pgas_th_scale"]) / 0.04))
        )

        pgas_amp = (csound_isco**2 * rho_isco) / (gamma * pgas_isco)

        pgas = pgas_amp * R ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["pgas_th_scale"]) / 0.04))
        )

    elif model == "cdaf":
        p = kwargs["power_law_index"]

        rho = kwargs["rho_amp"] * R ** (-p) * np.sin(TH) ** (2 * (1 / (gamma - 1.0)) - p) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-p) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["rho_th_scale"]) / 0.04))
        )

        csound_isco = 0.33

        pgas_isco = r_isco ** (-p - 1.0) * np.sin(np.pi / 2) ** (
            2 * (1 / (gamma - 1.0)) - p
        ) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["rho_th_scale"]) / 0.04))
        )

        pgas_amp = (csound_isco**2 * rho_isco) / (gamma * pgas_isco)

        pgas = pgas_amp * R ** (-p - 1.0) * np.sin(TH) ** (2 * (1 / (gamma - 1.0)) - p) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

    elif model == "simple":
        rho = np.ones_like(R * TH)
        pgas = np.ones_like(R * TH)

    else:
        raise ValueError("Unknown model: choose from bondi, simulation, cdaf, simple")

    return rho, pgas


# ------------------------------------------------------------------------------------------
# Metric
# ------------------------------------------------------------------------------------------

def compute_ks_spatial_metric(r, th, M=1.0, a=0.0):
    """
    Spatial metric, lapse and sqrt(-g) of Kerr in spherical Kerr-Schild (SKS) coordinates,
    matching Athena++ and Blacklight (radiation_geometry.cpp):
        gamma_rr     = 1 + 2Mr/Sigma
        gamma_rph    = -(1 + 2Mr/Sigma) a sin^2(theta)
        gamma_thth   = Sigma
        gamma_phph   = (r^2 + a^2 + 2Mr a^2 sin^2(theta)/Sigma) sin^2(theta)
        alpha        = 1/sqrt(1 + 2Mr/Sigma)
        sqrt(-g)     = Sigma sin(theta)
    All arrays have shape (1, Nth, Nr).
    """
    a = float(a)
    if abs(a) > abs(M):
        raise ValueError("Kerr spin must satisfy |a| <= M.")

    R = r[None, None, :]
    TH = th[None, :, None]
    sin2 = np.sin(TH)**2
    sigma = R**2 + a**2 * np.cos(TH)**2
    f = 2.0 * M * R / sigma

    gamma_rr = 1.0 + f
    gamma_rphi = -(1.0 + f) * a * sin2
    gamma_thetatheta = sigma
    gamma_phiphi = (R**2 + a**2 + f * a**2 * sin2) * sin2
    alpha = 1.0 / np.sqrt(1.0 + f)
    sqrt_minus_g = sigma * np.sin(TH)

    return gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi, alpha, sqrt_minus_g


# ------------------------------------------------------------------------------------------
# Velocity
# ------------------------------------------------------------------------------------------

def compute_velocity(r, th, uph_amp, cutoff_r_min, a, gamma_phiphi):
    """
    Purely azimuthal normal-frame velocity u~^i = (0, 0, u~^phi), stored as Athena++ vel1-3.

    Both steps depend only on the cylindrical radius
        R_cyl = sqrt(R^2 + r_c^2),   R = sqrt(r^2 + a^2) sin(theta),
    where R is the Kerr-Schild cylindrical radius and r_c = cutoff_r_min.

    1. Flat-space profile, Keplerian-shaped (Omega ~ R_cyl^(-3/2)):
        W v_phi = uph_amp R R_cyl^(-3/2)
    2. Metric correction to the contravariant SKS component:
        u~^phi = W v_phi / sqrt(gamma_phiphi)
    """
    R = np.sqrt(r[None, None, :]**2 + a**2) * np.sin(th[None, :, None])
    R_cyl = np.sqrt(R**2 + cutoff_r_min**2)
    Wvph = uph_amp * R * R_cyl**(-1.5)
    uuph = Wvph / np.sqrt(gamma_phiphi)
    return np.zeros_like(uuph), np.zeros_like(uuph), 0.0*uuph


# ------------------------------------------------------------------------------------------
# Random magnetic field
# ------------------------------------------------------------------------------------------

# def compute_random_B_field(r, th, ph, gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi,
#                            amp=1.0, seed=140998, r_cut=None):
#     """
#     Isotropic Gaussian random field as contravariant SKS coordinate components B^i.
#
#     1. Draw independent Gaussian Cartesian components (Bx, By, Bz) in every cell.
#     2. Rotate to the orthonormal spherical frame (B^rhat, B^thhat, B^phhat).
#     3. Convert to contravariant SKS components with an orthonormal triad of gamma_ij
#        (Gram-Schmidt starting from d_phi, since gamma_rphi != 0 for a != 0):
#            e_phhat = d_phi / sqrt(gamma_phph)
#            e_thhat = d_th  / sqrt(gamma_thth)
#            e_rhat  = (d_r - (gamma_rph / gamma_phph) d_phi) / sqrt(D),
#            D       = gamma_rr - gamma_rph^2 / gamma_phph
#        so that
#            B^r   = B^rhat / sqrt(D)
#            B^th  = B^thhat / sqrt(gamma_thth)
#            B^ph  = B^phhat / sqrt(gamma_phph) - (gamma_rph / gamma_phph) B^r
#        and gamma_ij B^i B^j = (B^rhat)^2 + (B^thhat)^2 + (B^phhat)^2 exactly.
#        The phi part matches the loop script (B^phi = B_phi / sqrt(gamma_phiphi)).
#        For a = 0: B^r = B^rhat / sqrt(1 + 2M/r), B^th = B^thhat / r, B^ph = B^phhat / (r sin th).
#
#     The field is not divergence-free (white noise cell to cell).
#     If r_cut is given, the field is set to zero for r > r_cut.
#     """
#     rng = np.random.default_rng(seed)
#
#     Nph, Nth, Nr = len(ph), len(th), len(r)
#     shape = (Nph, Nth, Nr)
#
#     # Step 1: isotropic random field in Cartesian components
#     Bx = amp * rng.normal(0.0, 1.0, size=shape)
#     By = amp * rng.normal(0.0, 1.0, size=shape)
#     Bz = amp * rng.normal(0.0, 1.0, size=shape)
#
#     PH = ph[:, None, None]
#     TH = th[None, :, None]
#     sin_th = np.sin(TH)
#     cos_th = np.cos(TH)
#     sin_ph = np.sin(PH)
#     cos_ph = np.cos(PH)
#
#     # Step 2: Cartesian -> orthonormal spherical
#     B_rhat = Bx * sin_th * cos_ph + By * sin_th * sin_ph + Bz * cos_th
#     B_thhat = Bx * cos_th * cos_ph + By * cos_th * sin_ph - Bz * sin_th
#     B_phhat = -Bx * sin_ph + By * cos_ph
#     del Bx, By, Bz
#
#     # Step 3: orthonormal -> contravariant SKS components
#     D = gamma_rr - gamma_rphi**2 / gamma_phiphi
#     # Br = B_rhat / np.sqrt(D)
#     # Bth = B_thhat / np.sqrt(gamma_thetatheta)
#     # Bphi = B_phhat / np.sqrt(gamma_phiphi) - (gamma_rphi / gamma_phiphi) * Br
#     Br = B_rhat
#     Bth = B_thhat/r[None,None,:]
#     Bphi = B_phhat/(r[None,None,:]*sin_th)
#
#     del B_rhat, B_thhat, B_phhat
#
#     return Br, Bth, Bphi

def compute_random_B_field(r, th, ph, kwargs):
  # Calculate magnetic field (random_normed)
  rng = np.random.default_rng(kwargs['random_seed'])
  shape = (len(ph), len(th), len(r))
  bbr  = rng.uniform(-1.0, 1.0, size=shape)
  bbth = rng.uniform(-1.0, 1.0, size=shape) / r[None, None, :]
  bbph = (
      rng.uniform(-1.0, 1.0, size=shape)
      / (r[None, None, :] * np.sin(th)[None, :, None])
  )

  return bbr, bbth, bbph



def compute_B_sq(Br, Bth, Bphi, gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi):
    """
    Full field magnitude B^2 = gamma_ij B^i B^j in SKS, including the r-phi cross term.
    No lapse or velocity factors (not the fluid-frame b^2).
    """
    return (gamma_rr * Br**2 + 2.0 * gamma_rphi * Br * Bphi
            + gamma_thetatheta * Bth**2 + gamma_phiphi * Bphi**2)


# ------------------------------------------------------------------------------------------
# Beta normalisation
# ------------------------------------------------------------------------------------------

def normalize_beta(Br, Bth, Bphi, pgas, r, th,
                   gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi,
                   target_beta, r_beta, target_theta):
    """
    Scale B to achieve target beta = 2p / <B^2>_phi at (r_beta, target_theta), with
    B^2 = gamma_ij B^i B^j of the random field. One global factor is applied everywhere.
    """
    i_th = np.argmin(np.abs(th - target_theta))
    i_r = np.argmin(np.abs(r - r_beta))
    p_ref = pgas[0, i_th, i_r]

    Bsq_ref = np.mean(
        gamma_rr[0, i_th, i_r] * Br[:, i_th, i_r]**2
        + 2.0 * gamma_rphi[0, i_th, i_r] * Br[:, i_th, i_r] * Bphi[:, i_th, i_r]
        + gamma_thetatheta[0, i_th, i_r] * Bth[:, i_th, i_r]**2
        + gamma_phiphi[0, i_th, i_r] * Bphi[:, i_th, i_r]**2)
    if Bsq_ref <= 0.0:
        raise RuntimeError("Reference B^2 is non-positive (is r_beta inside r_cut?).")

    Bnorm = np.sqrt(2.0 * p_ref / target_beta) / np.sqrt(Bsq_ref)
    return Bnorm, Bnorm * Br, Bnorm * Bth, Bnorm * Bphi


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def main(**kwargs):

    # Grid
    lrf = np.linspace(np.log(kwargs["r_min"]), np.log(kwargs["r_max"]), kwargs["n_r"] + 1)
    rf = np.exp(lrf)
    thf = np.linspace(0.0, np.pi, kwargs["n_th"] + 1)
    phf = np.linspace(0.0, 2.0 * np.pi, kwargs["n_ph"] + 1)
    r = 0.5 * (rf[:-1] + rf[1:])
    th = 0.5 * (thf[:-1] + thf[1:])
    ph = 0.5 * (phf[:-1] + phf[1:])

    # Density and pressure
    rho, pgas = compute_rho_pgas(r, th, kwargs)

    # Metric
    M = 1.0
    a = kwargs["spin"]
    gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi, alpha, _ = \
        compute_ks_spatial_metric(r, th, M=M, a=a)

    # Normal-frame velocity u~^i, azimuthal only
    uur, uuth, uuph = compute_velocity(r, th, kwargs["uph_amp"], kwargs["r_min"], a,
                                       gamma_phiphi)

    # Random field: contravariant SKS components
    # Br, Bth, Bphi = compute_random_B_field(
    #     r, th, ph, gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi,
    #     amp=1.0, seed=kwargs["seed"], r_cut=kwargs["rand_r_cut"])
    Br, Bth, Bphi = compute_random_B_field(r, th, ph, kwargs)
    print("Mean B^r, B^theta, B^phi:", np.mean(Br), np.mean(Bth), np.mean(Bphi))

    # Beta normalisation
    Bnorm, Br, Bth, Bphi = normalize_beta(
        Br, Bth, Bphi, pgas, r, th,
        gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi,
        kwargs["target_beta"], kwargs["r_beta"], kwargs["target_theta"])
    print("Magnetic normalization:", Bnorm)

    # Diagnostics
    Bsq = compute_B_sq(Br, Bth, Bphi, gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi)
    i_th = np.argmin(np.abs(th - kwargs["target_theta"]))
    i_r = np.argmin(np.abs(r - kwargs["r_beta"]))
    print("beta at reference point (2p/<B^2>_phi):",
          2.0 * pgas[0, i_th, i_r] / np.mean(Bsq[:, i_th, i_r]))

    # Write Athena++ athdf
    with h5py.File(kwargs["filename"], "w") as f:
        f.attrs.create("NumCycles", 0, dtype=np.int32)
        f.attrs.create("Time", 0.0, dtype=np.float32)
        f.attrs.create("Coordinates", "kerr-schild", dtype="|S11")
        f.attrs.create("RootGridX1", (rf[0], rf[-1], (rf[-1] / rf[0])**(1.0 / len(r))),
                       dtype=np.float32)
        f.attrs.create("RootGridX2", (thf[0], thf[-1], 1.0), dtype=np.float32)
        f.attrs.create("RootGridX3", (phf[0], phf[-1], 1.0), dtype=np.float32)
        f.attrs.create("RootGridSize", (len(r), len(th), len(ph)), dtype=np.int32)
        f.attrs.create("NumMeshBlocks", 1, dtype=np.int32)
        f.attrs.create("MeshBlockSize", (len(r), len(th), len(ph)), dtype=np.int32)
        f.attrs.create("MaxLevel", 0, dtype=np.int32)
        f.attrs.create("NumVariables", [6, 3], dtype=np.int32)
        f.attrs.create("DatasetNames", ["prim", "B"], dtype="|S21")
        f.attrs.create("VariableNames",
                       ["rho", "press", "vel1", "vel2", "vel3", "Bsq", "Bcc1", "Bcc2", "Bcc3"],
                       dtype="|S21")

        f.create_dataset("Levels", data=(0,), dtype=np.int32)
        f.create_dataset("LogicalLocations", data=(0, 0, 0), shape=(1, 3), dtype=np.int64)
        f.create_dataset("x1f", data=rf, shape=(1, len(rf)), dtype=np.float32)
        f.create_dataset("x2f", data=thf, shape=(1, len(thf)), dtype=np.float32)
        f.create_dataset("x3f", data=phf, shape=(1, len(phf)), dtype=np.float32)
        f.create_dataset("x1v", data=r, shape=(1, len(r)), dtype=np.float32)
        f.create_dataset("x2v", data=th, shape=(1, len(th)), dtype=np.float32)
        f.create_dataset("x3v", data=ph, shape=(1, len(ph)), dtype=np.float32)

        prim = f.create_dataset("prim", shape=(6, 1, len(ph), len(th), len(r)), dtype=np.float32)
        prim[0, 0] = rho
        prim[1, 0] = pgas
        prim[2, 0] = uur
        prim[3, 0] = uuth
        prim[4, 0] = uuph
        prim[5, 0] = Bsq

        # Contravariant KS coordinate components B^i
        B = f.create_dataset("B", shape=(3, 1, len(ph), len(th), len(r)), dtype=np.float32)
        B[0, 0] = Br
        B[1, 0] = Bth
        B[2, 0] = Bphi


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("filename", help="output file")
    parser.add_argument("--format", default="athdf", choices=["athdf"])
    parser.add_argument("--spin", type=float, default=0.0, help="Kerr spin a/M (|spin| <= 1)")

    r_min = 2.0 * 25.0**(-16.15 / 75.0)
    r_max = 2.0 * 25.0**(76.0 / 75.0)

    parser.add_argument("--r_min", type=float, default=r_min)
    parser.add_argument("--r_max", type=float, default=r_max)
    parser.add_argument("--n_r", type=int, default=100)
    parser.add_argument("--n_th", type=int, default=50)
    parser.add_argument("--n_ph", type=int, default=50)

    # Density / pressure
    parser.add_argument("--model", default="simple",
                        choices=["bondi", "simulation", "cdaf", "simple"])
    parser.add_argument("--rho_amp", type=float, default=1.0)
    parser.add_argument("--rho_r_power_bondi", type=float, default=1.5)
    parser.add_argument("--rho_r_power_simulation", type=float, default=1.0)
    parser.add_argument("--rho_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--pgas_r_power_simulation", type=float, default=2.0)
    parser.add_argument("--pgas_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--gamma", type=float, default=4.0 / 3.0)
    parser.add_argument("--power_law_index", type=float, default=0.5)

    # Velocity
    r_isco = 6.0
    omega_isco = r_isco**(-1.5)
    gamma_isco = (1.0 - 2.0 / r_isco - r_isco**2 * omega_isco**2)**(-0.5)
    uph_r_power = 1.5
    uph_amp = gamma_isco * omega_isco * r_isco**uph_r_power

    parser.add_argument("--r_isco", type=float, default=r_isco)
    parser.add_argument("--uph_amp", type=float, default=uph_amp)

    # Random field
    parser.add_argument("--seed", type=int, default=140998, help="RNG seed for random field")
    parser.add_argument("--rand_r_cut", type=float, default=None,
                        help="zero the random field for r > rand_r_cut (default: no cut)")
    parser.add_argument("--random_seed", type=int, default=0,
                        help="seed for random magnetic field generation")

    # Beta normalisation
    parser.add_argument("--target_beta", type=float, default=1.0, help="target plasma beta")
    parser.add_argument("--r_beta", type=float, default=10.0,
                        help="radius for beta normalization")
    parser.add_argument("--target_theta", type=float, default=np.pi / 4.0,
                        help="theta for beta normalization")

    args = parser.parse_args()
    main(**vars(args))

    print("Total time:", time.time() - start, "s")