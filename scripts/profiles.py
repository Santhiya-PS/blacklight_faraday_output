#! /usr/bin/env python

"""
Script for generating mock data to be read by Blacklight.

Supported formats:
  - athena: Standard HDF5 (.athdf) format used by Athena++.
  - iharm3d: HDF5 format with most of the common iharm fields supplied.
  - harm3d: version of older Harm ascii/binary format without excessive duplicate information.
  - harm3d_ext: original version of harm3d, not supported by Blacklight but used by other
      ray-tracing codes.
"""

# Python standard modules
import argparse
from time import time

# Numerical modules
import numpy as np

# Other modules
import h5py
import time

start = time.time()


def spherical_radius(r):
    """Spherical radius (just identity, for clarity)."""
    return r


def cylindrical_radius(r, th):
    """R_cyl = r sin(theta)"""
    return r[None, None, :] * np.sin(th[None, :, None])


def compute_rho_pgas(r, th, kwargs):
    """
    Returns rho, pgas based on selected model:
    - bondi
    - simulation
    - cdaf
    """

    model = kwargs['model']

    R  = r[None, None, :]
    TH = th[None, :, None]

    r_isco = kwargs['r_isco']
    gamma  = kwargs['gamma']

    # ============================================================
    # BONDI (your current default)
    # ============================================================
    if model == 'bondi':

        rho = kwargs['rho_amp'] * R**(-kwargs['rho_r_power']) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['rho_th_scale']) / 0.04))

        rho_isco = kwargs['rho_amp'] * r_isco**(-kwargs['rho_r_power'])

        csound_isco = 0.1
        pgas_amp = csound_isco**2 / (gamma * (rho_isco**gamma)) / rho_isco

        pgas = pgas_amp * rho**gamma

    # ============================================================
    # SIMULATION PROFILE
    # ============================================================
    elif model == 'simulation':

        rho = kwargs['rho_amp'] * R**(-kwargs['rho_r_power']) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['rho_th_scale']) / 0.04))

        rho_isco = kwargs['rho_amp'] * r_isco**(-kwargs['rho_r_power'])

        csound_isco = 0.1

        pgas_isco = r_isco**(-kwargs['pgas_r_power']) * \
            0.5 * (1 - np.tanh((0.0 - kwargs['pgas_th_scale']) / 0.04))

        pgas_amp = csound_isco**2 / (gamma * pgas_isco) / rho_isco

        pgas = pgas_amp * R**(-kwargs['pgas_r_power']) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['pgas_th_scale']) / 0.04))

    # ============================================================
    # CDAF PROFILE
    # ============================================================
    elif model == 'cdaf':

        p = kwargs['power_law_index']

        rho = kwargs['rho_amp'] * R**(-p) * \
            np.sin(TH)**(2*(1/(gamma-1.0)) - p) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['rho_th_scale']) / 0.04))

        rho_isco = kwargs['rho_amp'] * r_isco**(-p)

        csound_isco = 0.1

        pgas_isco = r_isco**(-p-1.0) * \
            np.sin(np.pi/2)**(2*(1/(gamma-1.0)) - p) * \
            0.5 * (1 - np.tanh((0.0 - kwargs['rho_th_scale']) / 0.04))

        pgas_amp = csound_isco**2 / (gamma * pgas_isco) / rho_isco

        pgas = pgas_amp * R**(-p-1.0) * \
            np.sin(TH)**(2*(1/(gamma-1.0)) - p) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['rho_th_scale']) / 0.04))

    else:
        raise ValueError("Unknown model: choose from bondi, simulation, cdaf")

    return rho, pgas


# ============================================================
# Velocity
# ============================================================

def compute_velocity(r, th, uph_amp, cutoff_r_min):
    R = r[None, None, :]
    TH = th[None, :, None]

    R_cyl = np.maximum(cylindrical_radius(r, th), cutoff_r_min)

    uur = np.zeros_like(R_cyl)
    uuth = np.zeros_like(R_cyl)
    uuph = uph_amp * R_cyl**(-0.5)

    return uur, uuth, uuph


# ============================================================
# Background magnetic field
# ============================================================

def compute_background_B(r, th, ph, B0, Bph_no_flip=True,delta=0.02):
    R = r[None, None, :]
    TH = th[None, :, None]
    PH = ph[:, None, None]

    R_cyl = cylindrical_radius(r, th)

    bbz = B0 * R_cyl**(-2.0)

    bbr = np.cos(TH) * bbz * np.ones_like(PH)
    bbth = -np.sin(TH) * bbz * np.ones_like(PH)
    bbph = bbz * np.ones_like(TH) * np.ones_like(PH)

    if not Bph_no_flip:
        # bbph *= np.where(th > np.pi/2.0, -1.0, 1.0)[None, :, None]
        flip_factor = np.tanh((TH - np.pi/2) / delta)
        bbph *= flip_factor

    return bbr, bbth, bbph


# ============================================================
# Loop magnetic field
# ============================================================

# def compute_loop_field(r, th, ph, B0, Nloops, k_norm, rng):
#     R  = r[None, None, :]
#     TH = th[None, :, None]
#     PH = ph[:, None, None]

#     x = R * np.sin(TH) * np.cos(PH)
#     y = R * np.sin(TH) * np.sin(PH)
#     z = R * np.cos(TH)
#     rg=1.0

#     loop_xc = rng.uniform(-40.0 * rg, 40.0 * rg, Nloops)
#     loop_yc = rng.uniform(-30.0 * rg, 30.0 * rg, Nloops)
#     loop_zc = rng.uniform(-50.0 * rg, 50.0 * rg, Nloops)
#     loop_L  = rng.uniform(1.0 * rg, 20.0 * rg, Nloops)

#     Afake = (B0 * np.sin(TH))*(np.log(R)/R)

#     Aloops = np.zeros((len(ph), len(th), len(r)), dtype=Afake.dtype)
#     An = np.zeros_like(Aloops)
#     for n in range(Nloops):
#         rc = np.sqrt((x - loop_xc[n])**2 +
#                      (y - loop_yc[n])**2 +
#                      (z - loop_zc[n])**2)

#         mask = rc <= loop_L[n]
#         An = R * (loop_L[n] - rc) * np.exp(
#             1.0 - (loop_L[n]**2 / (loop_L[n] - rc)**2)
#         )
#         An *= mask
#         Aloops += k_norm * B0 * An

#     a_phi = Aloops

#     dr = np.gradient(r)
#     dth = np.gradient(th)

#     eps = 1e-2

#     rA = R * a_phi

#     d_rA_dr = np.gradient(rA, axis=2) / dr[None, None, :]
#     d_sinA_dth = np.gradient(np.sin(TH) * a_phi, axis=1) / dth[None, :, None]

#     bbr = d_sinA_dth / (R * (np.sin(TH) + eps))
#     bbth = -d_rA_dr / R
#     bbph = np.zeros_like(bbr)

#     return bbr, bbth, bbph


def compute_loop_field(r, th, ph, B0, Nloops, k_norm, rng, dtype=np.float64):
    # --- reshape coordinates (views, cheap) ---
    R  = r[None, None, :].astype(dtype)
    TH = th[None, :, None].astype(dtype)
    PH = ph[:, None, None].astype(dtype)

    # --- precompute trig (avoid recomputation) ---
    sinTH = np.sin(TH)
    cosTH = np.cos(TH)
    cosPH = np.cos(PH)
    sinPH = np.sin(PH)

    shape = (len(ph), len(th), len(r))

    # --- loop parameters ---
    rg = 1.0
    loop_xc = rng.uniform(-40.0 * rg, 40.0 * rg, Nloops).astype(dtype)
    loop_yc = rng.uniform(-30.0 * rg, 30.0 * rg, Nloops).astype(dtype)
    loop_zc = rng.uniform(-50.0 * rg, 50.0 * rg, Nloops).astype(dtype)
    loop_L  = rng.uniform(1.0 * rg, 20.0 * rg, Nloops).astype(dtype)

    # --- output ---
    Aloops = np.zeros(shape, dtype=dtype)

    # --- reusable buffers (avoid reallocations) ---
    rc   = np.empty(shape, dtype=dtype)
    diff = np.empty(shape, dtype=dtype)
    expo = np.empty(shape, dtype=dtype)

    for n in range(Nloops):
        # Compute distance WITHOUT storing x,y,z arrays
        dx = R * sinTH * cosPH - loop_xc[n]
        dy = R * sinTH * sinPH - loop_yc[n]
        dz = R * cosTH         - loop_zc[n]

        # rc = sqrt(dx^2 + dy^2 + dz^2)
        np.square(dx, out=rc)
        rc += dy * dy
        rc += dz * dz
        np.sqrt(rc, out=rc)

        # diff = L - rc
        np.subtract(loop_L[n], rc, out=diff)

        # mask: inside loop
        inside = diff > 0.0

        # expo = exp(1 - L^2 / (L - rc)^2)
        # avoid division by zero
        denom = diff * diff
        denom[~inside] = 1.0  # safe placeholder

        np.divide(loop_L[n]**2, denom, out=expo)
        expo *= -1.0
        expo += 1.0
        np.exp(expo, out=expo)

        # An = R * diff * expo (only inside)
        expo *= diff
        expo *= R
        expo *= inside  # zero outside

        Aloops += k_norm * B0 * expo

    # --- vector potential ---
    a_phi = Aloops

    # --- derivatives ---
    dr = np.gradient(r).astype(dtype)
    dth = np.gradient(th).astype(dtype)

    eps = dtype(1e-2)

    rA = R * a_phi

    d_rA_dr = np.gradient(rA, axis=2) / dr[None, None, :]
    d_sinA_dth = np.gradient(sinTH * a_phi, axis=1) / dth[None, :, None]

    bbr  = d_sinA_dth / (R * (sinTH + eps))
    bbth = -d_rA_dr / R
    bbph = np.zeros_like(bbr)

    return bbr, bbth, bbph


# ============================================================
# Beta normalization
# ============================================================

def normalize_beta(bbr, bbth, bbph, pgas, r, th, target_beta=1.0, r_beta=10.0):
    bsq = bbr*bbr + bbth*bbth + bbph*bbph

    i_th = np.argmin(np.abs(th - np.pi/4))
    i_r  = np.argmin(np.abs(r - r_beta))

    p_ref = pgas[0, i_th, i_r]

    b_ref_sq = (bbr[0,i_th,i_r]**2 +
                bbth[0,i_th,i_r]**2)

    Bnorm = np.sqrt(2 * p_ref / target_beta) / np.sqrt(b_ref_sq)

    return Bnorm*bbr, Bnorm*bbth, Bnorm*bbph

def main(**kwargs):

    lr_min = np.log(kwargs['r_min'])
    lr_max = np.log(kwargs['r_max'])
    lrf, dlr = np.linspace(lr_min, lr_max, kwargs['n_r'] + 1, retstep=True)
    rf = np.exp(lrf)
    thf, dth = np.linspace(0.0, np.pi, kwargs['n_th'] + 1, retstep=True)
    phf, dph = np.linspace(0.0, 2.0 * np.pi, kwargs['n_ph'] + 1, retstep=True)
    r = 0.5 * (rf[:-1] + rf[1:])
    th = 0.5 * (thf[:-1] + thf[1:])
    ph = 0.5 * (phf[:-1] + phf[1:])
    lr = np.log(r)
    x2f = thf / np.pi
    x2 = th / np.pi
    dx2 = dth / np.pi

    # ---------------- Hydro ----------------
    rho, pgas = compute_rho_pgas(r, th, kwargs)

    uur, uuth, uuph = compute_velocity(r, th,
                                       kwargs['uph_amp'],
                                       kwargs['cutoff_r_min'])

    # ---------------- Magnetic field ----------------
    B0 = 1.0

    bbr_bg, bbth_bg, bbph_bg = compute_background_B(
        r, th, ph, B0, kwargs['Bph_no_flip']
    )

    rng = np.random.default_rng(162738)

    bbr_loop, bbth_loop, bbph_loop = compute_loop_field(
        r, th, ph, B0,
        kwargs['Nloops'],
        kwargs['k_norm'],
        rng
    )

    r_cyl = r[None, None, :] * np.sin(th[None, :, None])
    # Combine fields (you can toggle this!)
    bbr = bbr_bg + (r_cyl)**(-2.0) * bbr_loop
    bbth = bbth_bg + (r_cyl)**(-2.0) * bbth_loop
    bbph = bbph_bg + (r_cyl)**(-2.0) * bbph_loop

    # bbr = bbr_bg
    # bbth = bbth_bg
    # bbph = bbph_bg

    # Normalize beta
    bbr, bbth, bbph = normalize_beta(
        bbr, bbth, bbph,
        pgas, r, th,
        kwargs['target_beta'],
        kwargs['r_beta']
    )

    # bsq = bbr*bbr + bbth * bbth + bbph *bbph
    # plasma_beta = 2*pgas/(bsq)


    # Calculate extra data for Harm formats
    if kwargs['format'] in ('iharm3d', 'harm3d', 'harm3d_ext'):

        # Calculate metric
        r_hor = 2.0
        sigma = r[None,None,:] ** 2
        f = 2.0 * r[None,None,:] / sigma
        g_tt = -(1.0 - f)
        g_tr = f
        g_tth = 0.0
        g_tph = 0.0
        g_rr = 1.0 + f
        g_rth = 0.0
        g_rph = 0.0
        g_thth = sigma
        g_thph = 0.0
        g_phph = r[None,None,:] ** 2 * np.sin(th[None,:,None]) ** 2
        gtt = -(1.0 + f)
        gtr = f
        gtth = 0.0
        gtph = 0.0
        alpha = 1.0 / np.sqrt(-gtt)
        g00 = gtt
        g01 = gtr / r[None,None,:]
        g02 = gtth / np.pi
        g03 = gtph
        alpha_alt = 1.0 / np.sqrt(-g00)
        det_alt = sigma * np.sin(th[None,:,None]) * r[None,None,:] * np.pi

        # Calculate thermodynamic quantities
        ugas = pgas / (kwargs['gamma_adi'] - 1.0)
        kappa = pgas / rho ** kwargs['gamma_adi']

        # Calculate velocity
        uut = np.sqrt(1.0 + g_rr * uur ** 2 + 2.0 * g_rth * uur * uuth + 2.0 * g_rph * uur * uuph \
            + g_thth * uuth ** 2 + 2.0 * g_thph * uuth * uuph + g_phph * uuph ** 2)
        ut = uut / alpha
        ur = uur - alpha * uut * gtr
        uth = uuth - alpha * uut * gtth
        uph = uuph - alpha * uut * gtph
        u_t = g_tt * ut + g_tr * ur + g_tth * uth + g_tph * uph
        u_r = g_tr * ut + g_rr * ur + g_rth * uth + g_rph * uph
        u_th = g_tth * ut + g_rth * ur + g_thth * uth + g_thph * uph
        u_ph = g_tph * ut + g_rph * ur + g_thph * uth + g_phph * uph
        u0 = ut
        u1 = ur / r[None,None,:]
        u2 = uth / np.pi
        u3 = uph
        u_0 = u_t
        u_1 = u_r * r[None,None,:]
        u_2 = u_th * np.pi
        u_3 = u_ph
        uu0 = alpha_alt * u0
        uu1 = u1 + alpha_alt * uu0 * g01
        uu2 = u2 + alpha_alt * uu0 * g02
        uu3 = u3 + alpha_alt * uu0 * g03

        # Calculate magnetic field
        bt = u_r * bbr + u_th * bbth + u_ph * bbph
        br = (bbr + bt * ur) / ut
        bth = (bbth + bt * uth) / ut
        bph = (bbph + bt * uph) / ut
        b_t = g_tt * bt + g_tr * br + g_tth * bth + g_tph * bph
        b_r = g_tr * bt + g_rr * br + g_rth * bth + g_rph * bph
        b_th = g_tth * bt + g_rth * br + g_thth * bth + g_thph * bph
        b_ph = g_tph * bt + g_rph * br + g_thph * bth + g_phph * bph
        b0 = bt
        b1 = br / r[None,None,:]
        b2 = bth / np.pi
        b3 = bph
        b_0 = b_t
        b_1 = b_r * r[None,None,:]
        b_2 = b_th * np.pi
        b_3 = b_ph
        bb1 = b1 * u0 - b0 * u1
        bb2 = b2 * u0 - b0 * u2
        bb3 = b3 * u0 - b0 * u3
        Bsq = b_0 * b0 + b_1 * b1 + b_2 * b2 + b_3 * b3
        # eps=1e-20
        plasma_beta = 2.0 * pgas / (Bsq)

    # Open athdf file for writing
    if kwargs['format'] == 'athdf':
        with h5py.File(kwargs['filename'], 'w') as f_out:

            # Write file-level attributes
            f_out.attrs.create('NumCycles', 0, dtype=np.int32)
            f_out.attrs.create('Time', 0.0, dtype=np.float32)
            f_out.attrs.create('Coordinates', 'kerr-schild', dtype='|S11')
            f_out.attrs.create('RootGridX1', (rf[0], rf[-1], (rf[-1] / rf[0]) ** (1.0 / len(r))),
                dtype=np.float32)
            f_out.attrs.create('RootGridX2', (thf[0], thf[-1], 1.0), dtype=np.float32)
            f_out.attrs.create('RootGridX3', (phf[0], phf[-1], 1.0), dtype=np.float32)
            f_out.attrs.create('RootGridSize', (len(r), len(th), len(ph)), dtype=np.int32)
            f_out.attrs.create('NumMeshBlocks', 1, dtype=np.int32)
            f_out.attrs.create('MeshBlockSize', (len(r), len(th), len(ph)), dtype=np.int32)
            f_out.attrs.create('MaxLevel', 0, dtype=np.int32)
            f_out.attrs.create('NumVariables', [5, 3], dtype=np.int32)
            f_out.attrs.create('DatasetNames', ['prim', 'B'], dtype='|S21')
            f_out.attrs.create('VariableNames',
                ['rho', 'press', 'vel1', 'vel2', 'vel3','Bcc1', 'Bcc2', 'Bcc3'], dtype='|S21')

            # Write grid data
            f_out.create_dataset('Levels', data=(0,), dtype=np.int32)
            f_out.create_dataset('LogicalLocations', data=(0,0,0), shape=(1,3), dtype=np.int64)
            f_out.create_dataset('x1f', data=rf, shape=(1,len(rf)), dtype=np.float32)
            f_out.create_dataset('x2f', data=thf, shape=(1,len(thf)), dtype=np.float32)
            f_out.create_dataset('x3f', data=phf, shape=(1,len(phf)), dtype=np.float32)
            f_out.create_dataset('x1v', data=r, shape=(1,len(r)), dtype=np.float32)
            f_out.create_dataset('x2v', data=th, shape=(1,len(th)), dtype=np.float32)
            f_out.create_dataset('x3v', data=ph, shape=(1,len(ph)), dtype=np.float32)


            # Write cell data
            f_out.create_dataset('prim', shape=(6,1,len(ph),len(th),len(r)), dtype=np.float32)
            f_out['prim'][0,0,...] = rho
            f_out['prim'][1,0,...] = pgas
            f_out['prim'][2,0,...] = uur
            f_out['prim'][3,0,...] = uuth
            f_out['prim'][4,0,...] = uuph
            f_out.create_dataset('B', shape=(3,1,len(ph),len(th),len(r)), dtype=np.float32)
            f_out['B'][0,0,...] = bbr
            f_out['B'][1,0,...] = bbth
            f_out['B'][2,0,...] = bbph

    # Open iharm3d file for writing
    elif kwargs['format'] == 'iharm3d':
        with h5py.File(kwargs['filename'], 'w') as f_out:

            # Write header data
            f_out.create_dataset('header/version', data=('iharm-blacklight',), dtype='|S20')
            f_out.create_dataset('header/gam', data=kwargs['gamma_adi'], dtype=np.float64)
            f_out.create_dataset('header/tf', data=0.0, dtype=np.float64)
            f_out.create_dataset('header/n1', data=len(r), dtype=np.int32)
            f_out.create_dataset('header/n2', data=len(th), dtype=np.int32)
            f_out.create_dataset('header/n3', data=len(ph), dtype=np.int32)
            f_out.create_dataset('header/metric', data=('MKS',), dtype='|S20')
            f_out.create_dataset('header/n_prim', data=9, dtype=np.int32)
            f_out.create_dataset('header/prim_names', data=('RHO','UU','U1','U2','U3','BETA','B1','B2','B3'),
                dtype='|S20')
            f_out.create_dataset('header/has_electrons', data=0, dtype=np.int32)
            f_out.create_dataset('header/geom/dx1', data=dlr, dtype=np.float64)
            f_out.create_dataset('header/geom/dx2', data=dx2, dtype=np.float64)
            f_out.create_dataset('header/geom/dx3', data=dph, dtype=np.float64)
            f_out.create_dataset('header/geom/startx1', data=lrf[0], dtype=np.float64)
            f_out.create_dataset('header/geom/startx2', data=x2f[0], dtype=np.float64)
            f_out.create_dataset('header/geom/startx3', data=phf[0], dtype=np.float64)
            f_out.create_dataset('header/geom/n_dim', data=4, dtype=np.int32)
            f_out.create_dataset('header/geom/mks/r_eh', data=r_hor, dtype=np.float64)
            f_out.create_dataset('header/geom/mks/r_in', data=rf[0], dtype=np.float64)
            f_out.create_dataset('header/geom/mks/r_out', data=rf[-1], dtype=np.float64)
            f_out.create_dataset('header/geom/mks/a', data=0.0, dtype=np.float64)
            f_out.create_dataset('header/geom/mks/hslope', data=1.0, dtype=np.float64)

            # Write time
            f_out.create_dataset('t', data=0.0, dtype=np.float64)

        # Write cell data
        data = []
        data.append(rho)
        data.append(ugas)
        data.append(uu1)
        data.append(uu2)
        data.append(uu3)
        data.append(plasma_beta)
        data.append(bb1)
        data.append(bb2)
        data.append(bb3)
        data = np.array(data, dtype=np.float32).transpose()
        f_out.create_dataset('prims', data=data, dtype=np.float32)

    # Open harm3d file for writing
    elif kwargs['format'] == 'harm3d':
        with open(kwargs['filename'], 'w') as f_out:

            # Write header data
            f_out.write('0.0 ')
            f_out.write('{0} {1} {2} '.format(len(r), len(th), len(ph)))
            f_out.write('{0:24.16e} {1:24.16e} {2:24.16e} '.format(lrf[0], x2f[0], phf[0]))
            f_out.write('{0:24.16e} {1:24.16e} {2:24.16e} '.format(dlr, dx2, dph))
            f_out.write('0.0 ')
            f_out.write('{0:24.16e} '.format(kwargs['gamma_adi']))
            f_out.write('{0:24.16e} '.format(rf[0]))
            f_out.write('1.0 ')
            f_out.write('8\n')

            # Write cell data
            data = []
            data.append(np.tile(lr[None,None,:], (len(ph), len(th), 1)))
            data.append(np.tile(x2[None,:,None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:,None,None], (1, len(th), len(r))))
            data.append(np.tile(r[None,None,:], (len(ph), len(th), 1)))
            data.append(np.tile(th[None,:,None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:,None,None], (1, len(th), len(r))))
            data.append(rho)
            data.append(ugas)
            data.append(u0)
            data.append(u1)
            data.append(u2)
            data.append(u3)
            data.append(plasma_beta)
            data.append(b0)
            data.append(b1)
            data.append(b2)
            data.append(b3)
            data = np.array(data, dtype=np.float32).transpose()
            data.tofile(f_out)

    # Open harm3d_ext file for writing
    elif kwargs['format'] == 'harm3d_ext':
        with open(kwargs['filename'], 'w') as f_out:

            # Write header data
            f_out.write('0.0 ')
            f_out.write('{0} {1} {2} '.format(len(r), len(th), len(ph)))
            f_out.write('{0:24.16e} {1:24.16e} {2:24.16e} '.format(lrf[0], x2f[0], phf[0]))
            f_out.write('{0:24.16e} {1:24.16e} {2:24.16e} '.format(dlr, dx2, dph))
            f_out.write('0.0 ')
            f_out.write('{0:24.16e} '.format(kwargs['gamma_adi']))
            f_out.write('{0:24.16e} '.format(rf[0]))
            f_out.write('1.0 ')
            f_out.write('8\n')

            # Write cell data
            data = []
            data.append(np.tile(np.arange(len(r))[None,None,:], (len(ph), len(th), 1)))
            data.append(np.tile(np.arange(len(th))[None,:,None], (len(ph), 1, len(r))))
            data.append(np.tile(np.arange(len(ph))[:,None,None], (1, len(th), len(r))))
            data.append(np.tile(lr[None,None,:], (len(ph), len(th), 1)))
            data.append(np.tile(x2[None,:,None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:,None,None], (1, len(th), len(r))))
            data.append(np.tile(r[None,None,:], (len(ph), len(th), 1)))
            data.append(np.tile(th[None,:,None], (len(ph), 1, len(r))))
            data.append(np.tile(ph[:,None,None], (1, len(th), len(r))))
            data.append(rho)
            data.append(ugas)
            data.append(uu1)
            data.append(uu2)
            data.append(uu3)
            data.append(plasma_beta)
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

    # Report invalid file format
    else:
        raise RuntimeError('Invalid format {0}.'.format(kwargs['format']))

# Parse inputs and execute main function
if __name__ == '__main__':


  parser = argparse.ArgumentParser()

  # ============================================================
  # File input
  # ============================================================
  parser.add_argument('filename', help='name of simulation data file to write')
  parser.add_argument('--format', default='athdf',
      help='file format (athdf, iharm3d, harm3d, harm3d_ext) to write')

  # ============================================================
  # Grid
  # ============================================================
  r_min = 2.0 * 25.0 ** (-1.0 / 75.0)
  r_max = 2.0 * 25.0 ** (76.0 / 75.0)

  parser.add_argument('--r_min', type=float, default=r_min)
  parser.add_argument('--r_max', type=float, default=r_max)
  parser.add_argument('--n_r', type=int, default=1000)
  parser.add_argument('--n_th', type=int, default=1000)
  parser.add_argument('--n_ph', type=int, default=2000)

  # ============================================================
  # Model selection
  # ============================================================
  parser.add_argument('--model', type=str, default='bondi',
      choices=['bondi', 'simulation', 'cdaf'],
      help='density/pressure model')

  # ============================================================
  # Density
  # ============================================================
  parser.add_argument('--rho_amp', type=float, default=1.0)
  parser.add_argument('--rho_r_power', type=float, default=1.5)
  parser.add_argument('--rho_th_scale', type=float, default=np.pi/4.0)
  parser.add_argument('--rho_floor', type=float, default=1.0e-8)

  # ============================================================
  # Pressure / EOS
  # ============================================================
  parser.add_argument('--pgas_amp', type=float, default=0.1,
      help='(unused if model uses polytropic normalization)')
  parser.add_argument('--pgas_r_power', type=float, default=1.25)
  parser.add_argument('--pgas_th_scale', type=float, default=np.pi/4.0)
  parser.add_argument('--pgas_floor', type=float, default=1.0e-9)

  parser.add_argument('--gamma', type=float, default=4/3)
  parser.add_argument('--gamma_adi', type=float, default=13.0/9.0)
  parser.add_argument('--kappa', type=float, default=0.1)

  # ============================================================
  # CDAF-specific
  # ============================================================
  parser.add_argument('--power_law_index', type=float, default=0.5,
      help='power-law index for CDAF profile')

  # ============================================================
  # ISCO (used for normalization)
  # ============================================================
  r_isco = 6.0
  parser.add_argument('--r_isco', type=float, default=r_isco,
      help='ISCO radius for normalization')

  # ============================================================
  # Velocity
  # ============================================================
  omega_isco = r_isco ** -1.5
  gamma_isco = (1.0 - 2.0 / r_isco - r_isco ** 2 * omega_isco ** 2) ** -0.5

  uph_r_power = 1.5
  uph_amp = gamma_isco * omega_isco * r_isco ** uph_r_power

  parser.add_argument('--uph_amp', type=float, default=uph_amp)
  parser.add_argument('--uph_r_power', type=float, default=uph_r_power)
  parser.add_argument('--uph_th_scale', type=float, default=np.pi/4.0)

  # ============================================================
  # Magnetic field (background)
  # ============================================================
  parser.add_argument('--Bph_amp', type=float, default=0.2)
  parser.add_argument('--Bph_r_power', type=float, default=2.0)
  parser.add_argument('--Bph_th_scale', type=float, default=np.pi/4.0)
  parser.add_argument('--Bph_no_flip', action='store_true')

  parser.add_argument('--Bz_amp', type=float, default=0.02)
  parser.add_argument('--Bz_R_power', type=float, default=0.625)

  # ============================================================
  # Magnetic loops (new)
  # ============================================================
  parser.add_argument('--Nloops', type=int, default=100,
      help='number of magnetic loops')

  parser.add_argument('--k_norm', type=float, default=1e-1,
      help='loop field normalization factor')

  # ============================================================
  # Plasma beta normalization (new)
  # ============================================================
  parser.add_argument('--target_beta', type=float, default=1.0,
      help='target plasma beta')

  parser.add_argument('--r_beta', type=float, default=10.0,
      help='radius for beta normalization')

  # ============================================================
  # Cutoffs
  # ============================================================
  parser.add_argument('--cutoff_r_min', type=float, default=2.0)
  parser.add_argument('--cutoff_r_max', type=float, default=500.0)
  parser.add_argument('--cutoff_th_min', type=float, default=np.pi/16.0)

  parser.add_argument('--pot_rho_cutoff', type=float, default=0.2)

  # ============================================================
  # Perturbations
  # ============================================================
  parser.add_argument('--pert_amp', type=float, default=0.2)
  parser.add_argument('--pert_n_r', type=float, default=3.0)
  parser.add_argument('--pert_n_th', type=float, default=2.0)
  parser.add_argument('--pert_n_ph', type=int, default=4)

  # ============================================================
  # Execute
  # ============================================================
  args = parser.parse_args()
  main(**vars(args))

  end = time.time()
  print(f"Execution time: {end - start} seconds")