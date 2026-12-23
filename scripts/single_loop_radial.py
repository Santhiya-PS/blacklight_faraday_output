#!/usr/bin/env python


import argparse
import numpy as np
from numba import njit, prange
from numba import set_num_threads, get_num_threads
import h5py
import time


set_num_threads(96)
print("Numba threads:", get_num_threads())

start = time.time()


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

        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_bondi"])  * (
            0.5 * (1 - np.tanh((np.abs(np.pi / 2.0 - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        csound_isco = 0.33
        pgas_amp = (csound_isco**2 * rho_isco) / (gamma * (rho_isco**gamma)) 
        pgas = pgas_amp * rho**gamma

    elif model == "simulation":
        rho = kwargs["rho_amp"] * R ** (-kwargs["rho_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-kwargs["rho_r_power_simulation"])* (
            0.5 * (1 - np.tanh((np.abs(np.pi/2.0 - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        csound_isco = 0.33

        pgas_isco = r_isco ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((0.0 - kwargs["pgas_th_scale"]) / 0.04))
        )

        pgas_amp = (csound_isco**2 * rho_isco)/ (gamma * pgas_isco)
        # pgas_amp = (csound_isco**2)/ (gamma * pgas_isco) /rho_isco
        print(rho_isco)



        pgas = pgas_amp * R ** (-kwargs["pgas_r_power_simulation"]) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["pgas_th_scale"]) / 0.04))
        )

    elif model == "cdaf":
        p = kwargs["power_law_index"]

        rho = kwargs["rho_amp"] * R ** (-p) * np.sin(TH) ** (2 * (1 / (gamma - 1.0)) - p) * (
            0.5 * (1 - np.tanh((np.abs(TH - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04))
        )

        rho_isco = kwargs["rho_amp"] * r_isco ** (-p)* (
            0.5 * (1 - np.tanh((np.abs(np.pi/2.0 - np.pi / 2.0) - kwargs["rho_th_scale"]) / 0.04)))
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

    else:
        raise ValueError("Unknown model: choose from bondi, simulation, cdaf")

    return rho, pgas


def compute_velocity(r, th, uph_amp, cutoff_r_min, a, gamma_phiphi):
    """
    Purely azimuthal normal-frame velocity u~^i = (0, 0, u~^phi), stored as Athena++ vel1-3.

    Both steps depend only on the cylindrical radius
        R_cyl = sqrt(R^2 + r_c^2),   R = sqrt(r^2 + a^2) sin(theta),
    where R is the Kerr-Schild cylindrical radius and r_c = cutoff_r_min.

    1. Flat-space profile, Keplerian-shaped (Omega ~ R_cyl^(-3/2)): the normal observer measures
       a Lorentz factor times speed along d_phi of
        W v_phi = uph_amp R R_cyl^(-3/2)

    2. Metric correction to the contravariant SKS component:
        u~^phi = W v_phi / sqrt(gamma_phiphi)

    In SKS the shift has no phi component, so u~^phi is also the four-velocity component u^phi.
    For a = 0, sqrt(gamma_phiphi) = R, so u~^phi = uph_amp R_cyl^(-3/2), the mock profile with
    cylindrical instead of spherical radius. Any u~^i gives a timelike four-velocity.
    """
    R     = np.sqrt(r[None, None, :]**2 + a**2) * np.sin(th[None, :, None])
    R_cyl = np.sqrt(R**2 + cutoff_r_min**2)
    Wvph  = uph_amp * R * R_cyl**(-1.5)
    uuph  = Wvph / np.sqrt(gamma_phiphi)
    return np.zeros_like(uuph), np.zeros_like(uuph), uuph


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
    """

    a = float(a)
    if abs(a) > abs(M):
        raise ValueError("Kerr spin must satisfy |a| <= M.")

    R      = r[None, None, :]
    TH     = th[None, :, None]
    sin2   = np.sin(TH)**2
    sigma  = R**2 + a**2 * np.cos(TH)**2
    f      = 2.0 * M * R / sigma

    gamma_rr         = 1.0 + f
    gamma_rphi       = -(1.0 + f) * a * sin2
    gamma_thetatheta = sigma
    gamma_phiphi     = (R**2 + a**2 + f * a**2 * sin2) * sin2
    alpha            = 1.0 / np.sqrt(1.0 + f)
    sqrt_minus_g     = sigma * np.sin(TH)

    return gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi, alpha, sqrt_minus_g


def compute_background_B(r, th, ph, B0, cutoff_r_min, a, gamma_phiphi,
                         Bph_no_flip=True, frac_B0=0.0):
    """
    Analytic background field as contravariant SKS coordinate components B^i = *F^{it}.

    Both parts depend only on the cylindrical radius
        R_cyl = sqrt(R^2 + r_c^2),   R = sqrt(r^2 + a^2) sin(theta),
    where R is the Kerr-Schild cylindrical radius and r_c = cutoff_r_min.

    1. Flat-space profiles, falling off as R_cyl^(-2):
        B_z   = B0 R_cyl^(-2)
        B_phi = frac_B0 B0 R_cyl^(-2)

    2. Metric correction to contravariant SKS components:
        B^r     =  B_z (r^2 + a^2) cos(theta) / Sigma
        B^theta = -B_z r sin(theta) / Sigma
        B^phi   =  B_phi / sqrt(gamma_phiphi)

    The poloidal part is the curl of the covariant potential A_phi = B0 ln(R_cyl / r_c) with
    sqrt(-g) = Sigma sin(theta), so it is divergence-free for any spin and has field lines on
    surfaces of constant R (vertical in Cartesian Kerr-Schild). Any axisymmetric B^phi is
    divergence-free. For a = 0 this is B^r = B_z cos(theta), B^theta = -B_z sin(theta) / r and
    B^phi = B_phi / R, the form of the mock. Like Athena++ there is no lapse factor. The sign of
    B^phi flips across the midplane unless Bph_no_flip is set.
    """
    R_    = r[None, None, :]
    TH    = th[None, :, None]
    ones  = np.ones_like(ph)[:, None, None]
    sigma = R_**2 + a**2 * np.cos(TH)**2
    R     = np.sqrt(R_**2 + a**2) * np.sin(TH)
    R_cyl = np.sqrt(R**2 + cutoff_r_min**2)

    # Flat-space profiles
    Bz        = B0 * R_cyl**(-2)
    Bphi_flat = frac_B0 * B0 * R_cyl**(-2)
    if not Bph_no_flip:
        Bphi_flat = Bphi_flat * np.where(th > np.pi / 2.0, -1.0, 1.0)[None, :, None]

    # Metric correction: contravariant SKS components
    Br   = Bz * (R_**2 + a**2) * np.cos(TH) / sigma * ones
    Bth  = -Bz * R_ * np.sin(TH) / sigma * ones
    Bphi = Bphi_flat / np.sqrt(gamma_phiphi) * ones

    return Br, Bth, Bphi


@njit(parallel=True)
def _compute_loop_field(r, th, ph, B0, Nloops, loop_xc, loop_yc, loop_zc, loop_L, k_norm, a,
                        loop_dx, loop_dy, loop_dz):
    """
    Loop field as contravariant SKS coordinate components B^i = *F^{it}.

    The loop profile val_n(r, theta, phi) of loop n is the flat-space magnitude of its vector
    potential, which points along a fixed, randomly oriented Cartesian unit vector
    d_n = (loop_dx[n], loop_dy[n], loop_dz[n]):
        A_cart = sum_n val_n d_n
    This is turned into covariant spherical components with the flat-space Jacobian
    (x = r sin(theta) cos(phi), y = r sin(theta) sin(phi), z = r cos(theta)):
        A_r     = A_cart . dx/dr
        A_theta = A_cart . dx/dtheta = r       (A_x cos(theta) cos(phi) + A_y cos(theta) sin(phi) - A_z sin(theta))
        A_phi   = A_cart . dx/dphi   = r sin(theta) (-A_x sin(phi) + A_y cos(phi))
    For d_n = e_phihat this reduces to the azimuthal A_phi = r sin(theta) * val of before.
    The field is the general-relativistic curl with sqrt(-g) = Sigma sin(theta):
        B^r     = (d(A_phi)/d(theta) - d(A_theta)/d(phi)) / (Sigma sin(theta))
        B^theta = (d(A_r)/d(phi)     - d(A_phi)/d(r))     / (Sigma sin(theta))
        B^phi   = (d(A_theta)/d(r)   - d(A_r)/d(theta))   / (Sigma sin(theta))
    This is divergence-free for any spin. With central differences (periodic in phi) the
    discrete divergence vanishes to round-off in the interior, because the r, theta and phi
    difference operators commute. For a = 0 it equals the flat curl in the coordinate basis.
    """
    Nr, Nth, Nph = len(r), len(th), len(ph)
    a_r   = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    a_th  = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    a_phi = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    eps   = 1e-20

    for k in prange(Nph):
        cos_phi = np.cos(ph[k])
        sin_phi = np.sin(ph[k])
        for j in range(Nth):
            sin_th = np.sin(th[j])
            cos_th = np.cos(th[j])
            for i in range(Nr):
                rr  = r[i]
                x   = rr * sin_th * cos_phi
                y   = rr * sin_th * sin_phi
                z   = rr * cos_th
                Ax  = 0.0
                Ay  = 0.0
                Az  = 0.0
                for n in range(Nloops):
                    dx = x - loop_xc[n]
                    dy = y - loop_yc[n]
                    dz = z - loop_zc[n]
                    rc = np.sqrt(dx*dx + dy*dy + dz*dz)
                    if rc <= loop_L[n]:
                        diff = loop_L[n] - rc
                        if diff == 0.0:
                            diff = eps
                        r_cyl_loop = np.sqrt(loop_xc[n]**2 + loop_yc[n]**2)
                        An  = rr * diff * np.exp(1.0 - loop_L[n]**2 / diff**2)
                        val = k_norm * B0 * An / r_cyl_loop**2
                        Ax += val * loop_dx[n]
                        Ay += val * loop_dy[n]
                        Az += val * loop_dz[n]
                # covariant A_r, A_theta, A_phi
                a_r[k, j, i]   = Ax * sin_th * cos_phi + Ay * sin_th * sin_phi + Az * cos_th
                a_th[k, j, i]  = rr * (Ax * cos_th * cos_phi + Ay * cos_th * sin_phi - Az * sin_th)
                a_phi[k, j, i] = rr * sin_th * (-Ax * sin_phi + Ay * cos_phi)

    # Central-difference grid spacings
    dr  = np.empty_like(r)
    dth = np.empty_like(th)
    dr[0]  = r[1]  - r[0];   dr[-1]  = r[-1]  - r[-2]
    dth[0] = th[1] - th[0];  dth[-1] = th[-1] - th[-2]
    for i in range(1, Nr  - 1): dr[i]  = 0.5 * (r[i+1]  - r[i-1])
    for j in range(1, Nth - 1): dth[j] = 0.5 * (th[j+1] - th[j-1])
    dph = ph[1] - ph[0]  # uniform, periodic

    br   = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    bth  = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    bphi = np.zeros((Nph, Nth, Nr), dtype=np.float64)

    for k in prange(Nph):
        kp = (k + 1) % Nph
        km = (k - 1) % Nph
        for j in range(Nth):
            sin_th = np.sin(th[j])
            cos_th = np.cos(th[j])
            for i in range(Nr):
                rr = r[i]

                if i == 0:
                    dAth_dr = (a_th[k,j,1]  - a_th[k,j,0])  / dr[0]
                    dAph_dr = (a_phi[k,j,1] - a_phi[k,j,0]) / dr[0]
                elif i == Nr - 1:
                    dAth_dr = (a_th[k,j,-1]  - a_th[k,j,-2])  / dr[-1]
                    dAph_dr = (a_phi[k,j,-1] - a_phi[k,j,-2]) / dr[-1]
                else:
                    dAth_dr = (a_th[k,j,i+1]  - a_th[k,j,i-1])  / (2.0*dr[i])
                    dAph_dr = (a_phi[k,j,i+1] - a_phi[k,j,i-1]) / (2.0*dr[i])

                if j == 0:
                    dAr_dth  = (a_r[k,1,i]   - a_r[k,0,i])   / dth[0]
                    dAph_dth = (a_phi[k,1,i] - a_phi[k,0,i]) / dth[0]
                elif j == Nth - 1:
                    dAr_dth  = (a_r[k,-1,i]   - a_r[k,-2,i])   / dth[-1]
                    dAph_dth = (a_phi[k,-1,i] - a_phi[k,-2,i]) / dth[-1]
                else:
                    dAr_dth  = (a_r[k,j+1,i]   - a_r[k,j-1,i])   / (2.0*dth[j])
                    dAph_dth = (a_phi[k,j+1,i] - a_phi[k,j-1,i]) / (2.0*dth[j])

                dAr_dph  = (a_r[kp,j,i]  - a_r[km,j,i])  / (2.0*dph)
                dAth_dph = (a_th[kp,j,i] - a_th[km,j,i]) / (2.0*dph)

                # General-relativistic curl: B^i = eps^{ijk} d_j A_k / sqrt(-g)
                sqrt_minus_g = (rr**2 + a**2 * cos_th**2) * (sin_th + eps)
                br[k, j, i]   = (dAph_dth - dAth_dph) / sqrt_minus_g
                bth[k, j, i]  = (dAr_dph  - dAph_dr)  / sqrt_minus_g
                bphi[k, j, i] = (dAth_dr  - dAr_dth)  / sqrt_minus_g

    return br, bth, bphi


def compute_single_loop_field(r, th, ph, B0, a, r_in=6.0, r_out=60.0, dth=1.0, cut=0.2):
    """
    One poloidal loop per phi plane, same centre at every phi.
        A_phi = B0 * max(Psi - cut, 0),   Psi = exp(-ln(r/r_c)^2 / (2 w^2)) * sin(theta)^k
    The outermost field line spans r_in..r_out in the midplane and +-dth around the midplane
    at the loop centre r_c = sqrt(r_in r_out). Psi depends on r only through ln(r), so
    B ~ d A / (r^2 sin(theta)) falls off as R^-2 (R = r sin(theta)) times an O(1) loop shape.
        B^r = d_theta A_phi / sqrt(-g),   B^theta = -d_r A_phi / sqrt(-g),   B^phi = 0
    """
    r_c  = np.sqrt(r_in * r_out)
    w    = np.log(r_c / r_in) / np.sqrt(-2.0 * np.log(cut))
    k    = np.log(cut) / np.log(np.cos(dth))
    lnx  = np.log(r[None, :] / r_c)
    Psi  = np.exp(-lnx**2 / (2.0 * w**2)) * np.sin(th[:, None])**k
    A    = B0 * np.maximum(Psi - cut, 0.0)

    # Central differences (same stencil as check_divergence), one-sided at the edges
    dA_dth = np.empty_like(A)
    dA_dr  = np.empty_like(A)
    dA_dth[1:-1] = (A[2:] - A[:-2]) / (th[2:] - th[:-2])[:, None]
    dA_dth[0]    = (A[1] - A[0]) / (th[1] - th[0]);  dA_dth[-1] = (A[-1] - A[-2]) / (th[-1] - th[-2])
    dA_dr[:, 1:-1] = (A[:, 2:] - A[:, :-2]) / (r[2:] - r[:-2])
    dA_dr[:, 0]    = (A[:, 1] - A[:, 0]) / (r[1] - r[0]);  dA_dr[:, -1] = (A[:, -1] - A[:, -2]) / (r[-1] - r[-2])

    sqrt_minus_g = (r[None, :]**2 + a**2 * np.cos(th[:, None])**2) * np.sin(th[:, None])
    ones = np.ones_like(ph)[:, None, None]
    br   =  dA_dth / sqrt_minus_g * ones
    bth  = -dA_dr  / sqrt_minus_g * ones
    return br, bth, np.zeros_like(br)


def compute_radial_loop_field(r, th, ph, B0, a, r1=4.0, r2=14.0, d=0.5, dth=1.0, cut=0.2):
    """
    Single axisymmetric loop that is radial between r1 and r2 (the field of view).
        A_phi = B0 * g(r) * h(theta)
        g = 0.5 (tanh((r - r1)/d) - tanh((r - r2)/d))     flat (= 1) between r1 and r2
        h = max(sin(theta)^k - cut, 0),  k = ln(cut) / ln(cos(dth))   (zero beyond pi/2 +- dth)
    Where g is flat, d_r A_phi = 0, so B^theta = 0: the field is spherical-radial, falls off as
    r^-2, and B_z / B_R = cot(theta). The vertical return legs sit at r1 and r2.
        B^r = d_theta A_phi / sqrt(-g),   B^theta = -d_r A_phi / sqrt(-g),   B^phi = 0
    """
    k = np.log(cut) / np.log(np.cos(dth))
    g = 0.5 * (np.tanh((r - r1) / d) - np.tanh((r - r2) / d))
    h = np.maximum(np.sin(th)**k - cut, 0.0)
    A = B0 * h[:, None] * g[None, :]

    # Central differences (same stencil as check_divergence), one-sided at the edges
    dA_dth = np.empty_like(A)
    dA_dr  = np.empty_like(A)
    dA_dth[1:-1] = (A[2:] - A[:-2]) / (th[2:] - th[:-2])[:, None]
    dA_dth[0]    = (A[1] - A[0]) / (th[1] - th[0]);  dA_dth[-1] = (A[-1] - A[-2]) / (th[-1] - th[-2])
    dA_dr[:, 1:-1] = (A[:, 2:] - A[:, :-2]) / (r[2:] - r[:-2])
    dA_dr[:, 0]    = (A[:, 1] - A[:, 0]) / (r[1] - r[0]);  dA_dr[:, -1] = (A[:, -1] - A[:, -2]) / (r[-1] - r[-2])

    sqrt_minus_g = (r[None, :]**2 + a**2 * np.cos(th[:, None])**2) * np.sin(th[:, None])
    ones = np.ones_like(ph)[:, None, None]
    br   =  dA_dth / sqrt_minus_g * ones
    bth  = -dA_dr  / sqrt_minus_g * ones
    return br, bth, np.zeros_like(br)


def split_cylindrical(Br, Bth, r, th):
    """
    Split a poloidal field into its cylindrical-R part and its z part (flat space, a = 0).
    Returns the coordinate components (B^r, B^theta) of each part. The parts on their own are
    not divergence-free; use them only for emission-only tests.
    """
    R_ = r[None, None, :];  TH = th[None, :, None]
    BR = Br * np.sin(TH) + R_ * Bth * np.cos(TH)
    Bz = Br * np.cos(TH) - R_ * Bth * np.sin(TH)
    return (BR * np.sin(TH), BR * np.cos(TH) / R_), (Bz * np.cos(TH), -Bz * np.sin(TH) / R_)


def compute_Bpol_sq(Br, Bth, gamma_rr, gamma_thetatheta):
    """
    Poloidal field magnitude B_pol^2 = gamma_ij B^i B^j for a field with only B^r and B^theta.
    In SKS gamma_rtheta = 0, and gamma_rphi only couples to B^phi, so this is exact for the
    poloidal part. No lapse or velocity factors (not the fluid-frame b^2).
    """
    return gamma_rr * Br**2 + gamma_thetatheta * Bth**2

def compute_B_sq(Br, Bth, Bphi, gamma_rr, gamma_thetatheta, gamma_phiphi):
    """
    Poloidal field magnitude B_pol^2 = gamma_ij B^i B^j for a field with only B^r and B^theta.
    In SKS gamma_rtheta = 0, and gamma_rphi only couples to B^phi, so this is exact for the
    poloidal part. No lapse or velocity factors (not the fluid-frame b^2).
    """
    return gamma_rr * Br**2 + gamma_thetatheta * Bth**2 + gamma_phiphi *Bphi**2


def normalize_beta(Br_, Bth_, Br, Bth, Bphi, pgas, r, th,
                   gamma_rr, gamma_thetatheta, target_beta, r_beta, target_theta):
    """Scale B to achieve target beta = 2p/B^2 at (r_beta, target_theta).
    Normalization B^2 is from the background poloidal field only."""
    i_th    = np.argmin(np.abs(th - target_theta))
    i_r     = np.argmin(np.abs(r  - r_beta))
    p_ref   = pgas[0, i_th, i_r]
    Bsq_ref = np.mean(compute_Bpol_sq(Br_, Bth_, gamma_rr, gamma_thetatheta)[:, i_th, i_r])
    if Bsq_ref <= 0.0:
        raise RuntimeError("Reference background B_pol^2 is non-positive.")
    Bnorm = np.sqrt(2.0 * p_ref / target_beta) / np.sqrt(Bsq_ref)
    return Bnorm, Bnorm * Br, Bnorm * Bth, Bnorm * Bphi


def check_divergence(r, th, ph, Br, Bth, Bphi, a):
    """
    Relative discrete divergence of the stored field, using central differences on interior cells:
        div = d_r(sqrt(-g) B^r) + d_theta(sqrt(-g) B^theta) + d_phi(sqrt(-g) B^phi),
    normalized globally: returns max|div| / max(|terms|) and sum|div| / sum(|terms|). Works slice
    by slice in phi to limit memory.
    The loop field is a discrete curl, so its contribution is at round-off (~1e-16). The analytic
    background field is exactly divergence-free, so its contribution is only the truncation error
    of this central-difference check and decreases as the grid is refined.
    """
    R_ = r[None, :]
    TH = th[:, None]
    sqrt_minus_g = (R_**2 + a**2 * np.cos(TH)**2) * np.sin(TH)
    dr  = (r[2:] - r[:-2])[None, :]
    dth = (th[2:] - th[:-2])[:, None]
    dph = ph[2] - ph[0]
    Nph = len(ph)
    max_div, max_scale, sum_div, sum_scale = 0.0, 0.0, 0.0, 0.0
    for k in range(Nph):
        kp, km = (k + 1) % Nph, (k - 1) % Nph
        f1 = sqrt_minus_g * Br[k]
        f2 = sqrt_minus_g * Bth[k]
        t1 = (f1[1:-1, 2:] - f1[1:-1, :-2]) / dr
        t2 = (f2[2:, 1:-1] - f2[:-2, 1:-1]) / dth
        t3 = (sqrt_minus_g * (Bphi[kp] - Bphi[km]))[1:-1, 1:-1] / dph
        # Skip one more layer of cells, where B itself came from one-sided differences of A
        t1, t2, t3 = t1[1:-1, 1:-1], t2[1:-1, 1:-1], t3[1:-1, 1:-1]
        div = np.abs(t1 + t2 + t3)
        scale = np.abs(t1) + np.abs(t2) + np.abs(t3)
        max_div, max_scale = max(max_div, div.max()), max(max_scale, scale.max())
        sum_div, sum_scale = sum_div + div.sum(), sum_scale + scale.sum()
    if max_scale == 0.0:
        return 0.0, 0.0
    return max_div / max_scale, sum_div / sum_scale


def main(**kwargs):

    # Grid
    lrf, _ = np.linspace(np.log(kwargs["r_min"]), np.log(kwargs["r_max"]), kwargs["n_r"] + 1, retstep=True)
    rf      = np.exp(lrf)
    thf, _  = np.linspace(0.0, np.pi,     kwargs["n_th"] + 1, retstep=True)
    phf, _  = np.linspace(0.0, 2.0*np.pi, kwargs["n_ph"] + 1, retstep=True)
    r  = 0.5 * (rf[:-1]  + rf[1:])
    th = 0.5 * (thf[:-1] + thf[1:])
    ph = 0.5 * (phf[:-1] + phf[1:])

    rho, pgas        = compute_rho_pgas(r, th, kwargs)

    M = 1.0
    a = kwargs["spin"]
    gamma_rr, gamma_rphi, gamma_thetatheta, gamma_phiphi, alpha, _ = \
        compute_ks_spatial_metric(r, th, M=M, a=a)

    # Normal-frame velocity u~^i, azimuthal only
    uur, uuth, uuph = compute_velocity(r, th, kwargs["uph_amp"], kwargs["r_min"], a,
                                       gamma_phiphi)

    # Background field: contravariant coordinate components
    B0 = 1.0
    # Br, Bth, Bphi = compute_background_B(
    #     r, th, ph, B0, kwargs["r_min"], a, gamma_phiphi,
    #     Bph_no_flip=kwargs["Bph_no_flip"], frac_B0=kwargs["Bph_amp"])

    # Loop field: contravariant coordinate components from the curl of randomly oriented A
    rng          = np.random.default_rng(140998)
    rmin_loops   = 1.0
    rmax_loops   = 10.0
    th_min_loops = np.pi / 4.0
    th_max_loops = 3.0 * np.pi / 4.0
 
    u_r      = rng.uniform(0.0, 1.0, kwargs["Nloops"])
    loop_r   = (rmin_loops**3 + u_r * (rmax_loops**3 - rmin_loops**3))**(1.0/3.0)
    loop_thc = np.arccos(rng.uniform(np.cos(th_max_loops), np.cos(th_min_loops), kwargs["Nloops"]))
    loop_phc = rng.uniform(0.0, 2.0*np.pi, kwargs["Nloops"])
    loop_xc  = loop_r * np.sin(loop_thc) * np.cos(loop_phc)
    loop_yc  = loop_r * np.sin(loop_thc) * np.sin(loop_phc)
    loop_zc  = loop_r * np.cos(loop_thc)
    loop_L   = rng.uniform(0.5, 0.51, kwargs["Nloops"])
    # Random (isotropic) Cartesian direction of each loop's vector potential
    loop_cosd = rng.uniform(-1.0, 1.0, kwargs["Nloops"])
    loop_phd  = rng.uniform(0.0, 2.0*np.pi, kwargs["Nloops"])
    loop_sind = np.sqrt(1.0 - loop_cosd**2)
    loop_dx   = loop_sind * np.cos(loop_phd)
    loop_dy   = loop_sind * np.sin(loop_phd)
    loop_dz   = loop_cosd


    br, bth, bphi = _compute_loop_field(
        r, th, ph, B0, kwargs["Nloops"],
        loop_xc, loop_yc, loop_zc, loop_L, kwargs["k_norm"], a,
        loop_dx, loop_dy, loop_dz)
    # br, bth, bphi = compute_single_loop_field(r, th, ph, B0, a)
    Br, Bth, Bphi = compute_radial_loop_field(r, th, ph, B0, a, r1=1.5, r2=18.0, d=0.25) 
    # Rescale loop to match background poloidal strength
    # Bsq_bg   = compute_Bpol_sq(Br, Bth, gamma_rr, gamma_thetatheta)
    # Bsq_loop = compute_Bpol_sq(br, bth, gamma_rr, gamma_thetatheta)
    # mask  = Bsq_loop > 0.0
    # ratio = np.sqrt(np.mean(Bsq_loop[mask] / Bsq_bg[mask])) 
    # print("Loop/background poloidal B ratio:", ratio)
    # br /= ratio;  bth /= ratio;  bphi /= ratio
    # frac_mean = 0.1

    # br *= frac_mean
    # bth *= frac_mean
    # bphi *= frac_mean
    # Br_tot   =  Br + br
    # Bth_tot  = Bth + bth
    # Bphi_tot = Bphi + bphi

    # Br_tot   = br
    # Bth_tot  = bth
    # Bphi_tot = bphi

    Br_tot   = Br
    Bth_tot  = Bth
    Bphi_tot = Bphi

    # Beta normalization on background poloidal field; scale total field
    Bnorm, Br_tot, Bth_tot, Bphi_tot = normalize_beta(
        Br_tot, Bth_tot, Br_tot, Bth_tot, Bphi_tot, pgas, r, th,
        gamma_rr, gamma_thetatheta,
        kwargs["target_beta"], kwargs["r_beta"], kwargs["target_theta"])
    print("Magnetic normalization:", Bnorm)

    # Test 1: keep only the cylindrical-R part or only the z part (same Bnorm as the full field)
    # (Br_R, Bth_R), (Br_z, Bth_z) = split_cylindrical(Br_tot, Bth_tot, r, th)
    # Br_tot, Bth_tot = Br_R, Bth_R      # R part only
    # Br_tot, Bth_tot = Br_z, Bth_z      # z part only

    # if not kwargs["skip_div_check"]:
    #     max_rel, mean_rel = check_divergence(r, th, ph, Br_tot, Bth_tot, Bphi_tot, a)
    #     print("Relative div(B) on interior cells: max {0:.3e}, integrated {1:.3e}".format(
    #         max_rel, mean_rel))

    i_th = np.argmin(np.abs(th - kwargs["target_theta"]))
    i_r  = np.argmin(np.abs(r  - kwargs["r_beta"]))
    Bsq = compute_B_sq(Br, Bth, Bphi, gamma_rr, gamma_thetatheta, gamma_phiphi)
    bsq = compute_B_sq(br, bth, bphi, gamma_rr, gamma_thetatheta, gamma_phiphi)
    # print("Mean beta at reference point:",
    #       np.mean(2.0 * pgas[:, i_th, i_r] / Bsq_pol[:, i_th, i_r]))

    # Write Athena++ athdf
    with h5py.File(kwargs["filename"], "w") as f:
        f.attrs.create("NumCycles",   0,             dtype=np.int32)
        f.attrs.create("Time",        0.0,           dtype=np.float32)
        f.attrs.create("Coordinates", "kerr-schild", dtype="|S11")
        f.attrs.create("RootGridX1",  (rf[0], rf[-1], (rf[-1]/rf[0])**(1.0/len(r))), dtype=np.float32)
        f.attrs.create("RootGridX2",  (thf[0], thf[-1], 1.0), dtype=np.float32)
        f.attrs.create("RootGridX3",  (phf[0], phf[-1], 1.0), dtype=np.float32)
        f.attrs.create("RootGridSize",  (len(r), len(th), len(ph)), dtype=np.int32)
        f.attrs.create("NumMeshBlocks", 1,                          dtype=np.int32)
        f.attrs.create("MeshBlockSize", (len(r), len(th), len(ph)), dtype=np.int32)
        f.attrs.create("MaxLevel",      0,                          dtype=np.int32)
        f.attrs.create("NumVariables",  [7, 3],                     dtype=np.int32)
        f.attrs.create("DatasetNames",  ["prim", "B"],              dtype="|S21")
        f.attrs.create("VariableNames",
                       ["rho", "press", "vel1", "vel2", "vel3", "Bsq", "bsq", "Bcc1", "Bcc2", "Bcc3"],
                       dtype="|S21")

        f.create_dataset("Levels",           data=(0,),      dtype=np.int32)
        f.create_dataset("LogicalLocations", data=(0, 0, 0), shape=(1, 3), dtype=np.int64)
        f.create_dataset("x1f", data=rf,  shape=(1, len(rf)),  dtype=np.float32)
        f.create_dataset("x2f", data=thf, shape=(1, len(thf)), dtype=np.float32)
        f.create_dataset("x3f", data=phf, shape=(1, len(phf)), dtype=np.float32)
        f.create_dataset("x1v", data=r,   shape=(1, len(r)),   dtype=np.float32)
        f.create_dataset("x2v", data=th,  shape=(1, len(th)),  dtype=np.float32)
        f.create_dataset("x3v", data=ph,  shape=(1, len(ph)),  dtype=np.float32)

        prim = f.create_dataset("prim", shape=(7, 1, len(ph), len(th), len(r)), dtype=np.float32)
        prim[0, 0] = rho;  prim[1, 0] = pgas
        prim[2, 0] = uur;  prim[3, 0] = uuth;  prim[4, 0] = uuph; prim[5, 0] = Bsq; prim[6, 0] = bsq

        # Contravariant KS coordinate components B^i
        B = f.create_dataset("B", shape=(3, 1, len(ph), len(th), len(r)), dtype=np.float32)
        B[0, 0] = Br_tot
        B[1, 0] = Bth_tot
        B[2, 0] = Bphi_tot


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("filename", help="output file")
    parser.add_argument("--format",  default="athdf", choices=["athdf"])
    parser.add_argument("--spin",    type=float, default=0.0, help="Kerr spin a/M (|spin| <= 1)")

    r_min = 2.0 * 25.0**(-16.15 / 75.0)
    r_max = 2.0 * 25.0**(91.152 / 75.0)
    # r_max = 2.0 * 25.0**(144.80 / 75.0)

    parser.add_argument("--r_min",  type=float, default=r_min)
    parser.add_argument("--r_max",  type=float, default=r_max)
    parser.add_argument("--n_r",    type=int,   default=1000)
    parser.add_argument("--n_th",   type=int,   default=500)
    parser.add_argument("--n_ph",   type=int,   default=500)

    parser.add_argument("--model",  default="bondi", choices=["bondi", "simulation", "cdaf"])
    parser.add_argument("--rho_amp",                type=float, default=1.0)
    parser.add_argument("--rho_r_power_bondi",      type=float, default=1.5)
    parser.add_argument("--rho_r_power_simulation", type=float, default=1.0)
    parser.add_argument("--rho_th_scale",           type=float, default=np.pi / 4.0)
    parser.add_argument("--rho_floor",              type=float, default=1.0e-8)
    # parser.add_argument("--pgas_amp",               type=float, default=0.1)
    parser.add_argument("--pgas_r_power_simulation",type=float, default=2.0)
    parser.add_argument("--pgas_th_scale",          type=float, default=np.pi / 4.0)
    # parser.add_argument("--pgas_floor",             type=float, default=1.0e-9)
    parser.add_argument("--gamma",           type=float, default=4.0 / 3.0)
    # parser.add_argument("--gamma_adi",       type=float, default=13.0 / 9.0)
    # parser.add_argument("--kappa",           type=float, default=0.1)
    parser.add_argument("--power_law_index", type=float, default=0.5)

    r_isco     = 6.0
    omega_isco = r_isco**(-1.5)
    gamma_isco = (1.0 - 2.0/r_isco - r_isco**2 * omega_isco**2)**(-0.5)
    uph_r_power = 1.5
    uph_amp     = gamma_isco * omega_isco * r_isco**uph_r_power

    parser.add_argument("--r_isco",       type=float, default=r_isco)
    parser.add_argument("--uph_amp",      type=float, default=uph_amp)
    parser.add_argument("--uph_r_power",  type=float, default=uph_r_power)
    parser.add_argument("--uph_th_scale", type=float, default=np.pi / 4.0)

    parser.add_argument("--Bph_amp",      type=float, default=0.5,
                        help="toroidal background field relative to the vertical one")
    parser.add_argument("--Bph_r_power",  type=float, default=2.0)
    parser.add_argument("--Bph_th_scale", type=float, default=np.pi / 4.0)
    parser.add_argument("--Bph_no_flip",  action="store_true")


    parser.add_argument("--Nloops",  type=int,   default=100, help="number of magnetic loops")
    parser.add_argument("--k_norm",  type=float, default=1.0,    help="loop field normalization")

    parser.add_argument("--target_beta",  type=float, default=1.0,         help="target plasma beta")
    parser.add_argument("--r_beta",       type=float, default=10.0,        help="radius for beta normalization")
    parser.add_argument("--target_theta", type=float, default=np.pi / 4.0, help="theta for beta normalization")
    parser.add_argument("--skip_div_check", action="store_true", help="skip the div(B) diagnostic")

    args = parser.parse_args()
    main(**vars(args))

    print("Total time:", time.time() - start, "s")