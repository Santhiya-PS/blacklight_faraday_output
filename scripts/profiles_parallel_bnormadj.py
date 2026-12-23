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



import argparse


import numpy as np
from numba import njit, prange
from numba import set_num_threads, get_num_threads
set_num_threads(96)   #set the number of cores or threads in general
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


    model = kwargs['model']

    R  = r[None, None, :]
    TH = th[None, :, None]

    r_isco = kwargs['r_isco']
    gamma  = kwargs['gamma']


    if model == 'bondi':

        rho = kwargs['rho_amp'] * R**(-kwargs['rho_r_power_bondi']) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['rho_th_scale']) / 0.04))

        rho_isco = kwargs['rho_amp'] * r_isco**(-kwargs['rho_r_power_bondi'])

        csound_isco = 0.1
        pgas_amp = csound_isco**2 / (gamma * (rho_isco**gamma)) / rho_isco

        pgas = pgas_amp * rho**gamma

    elif model == 'simulation':

        rho = kwargs['rho_amp'] * R**(-kwargs['rho_r_power_simulation']) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['rho_th_scale']) / 0.04))

        rho_isco = kwargs['rho_amp'] * r_isco**(-kwargs['rho_r_power_simulation'])

        csound_isco = 0.1

        pgas_isco = r_isco**(-kwargs['pgas_r_power_simulation']) * \
            0.5 * (1 - np.tanh((0.0 - kwargs['pgas_th_scale']) / 0.04))

        pgas_amp = csound_isco**2 / (gamma * pgas_isco) / rho_isco

        pgas = pgas_amp * R**(-kwargs['pgas_r_power_simulation']) * \
            0.5 * (1 - np.tanh((np.abs(TH - np.pi/2.0) - kwargs['pgas_th_scale']) / 0.04))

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




def compute_velocity(r, th, uph_amp, cutoff_r_min):
    R = r[None, None, :]
    TH = th[None, :, None]

    R_cyl = cylindrical_radius(r, th, cutoff_r_min)

    uur = np.zeros_like(R_cyl)
    uuth = np.zeros_like(R_cyl)
    uuph = uph_amp * R_cyl**(-0.5)

    return uur, uuth, uuph



def compute_background_B(r, th, ph, B0, cutoff_r_min, Bph_no_flip=True, frac_B0=0.0):
    R = r[None, None, :]
    TH = th[None, :, None]
    PH = ph[:, None, None]

    R_cyl = cylindrical_radius(r, th, cutoff_r_min)
    bbz = B0 * R_cyl**(-2.0)

    bbr = np.cos(TH) * bbz * np.ones_like(PH)
    bbth = -np.sin(TH) * bbz * np.ones_like(PH)
    bbph = bbz * np.ones_like(TH) * np.ones_like(PH)

    if not Bph_no_flip:
        bbph *= np.where(th > np.pi/2.0, -1.0, 1.0)[None, :, None]

    return bbr, bbth, frac_B0*bbph




@njit(parallel=True) #This part sets parallel distribution across threads
def compute_loop_field_numba(r, th, ph, B0, Nloops,
                             loop_xc, loop_yc, loop_zc, loop_L, k_norm):

    Nr = len(r)
    Nth = len(th)
    Nph = len(ph)

    
    a_phi = np.zeros((Nph, Nth, Nr), dtype=np.float64)

    eps = 1e-20


    for k in prange(Nph):  #distribute phi and not the turbulent loops
        phi = ph[k]
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)

        for j in range(Nth):   #assigning indices and calculating sin, cos theta beforehead rather than calculating them withing the loop
            theta = th[j]
            sin_th = np.sin(theta)
            cos_th = np.cos(theta)

            for i in range(Nr):
                rr = r[i]

                 
                x = rr * sin_th * cos_phi # these are calculated on the fly unlike multiprocessing, so saves memory as well
                y = rr * sin_th * sin_phi
                z = rr * cos_th
                r_cyl = rr * sin_th

                val = 0.0

                for n in range(Nloops):
                    dx = x - loop_xc[n]
                    dy = y - loop_yc[n]
                    dz = z - loop_zc[n]

                    rc = np.sqrt(dx*dx + dy*dy + dz*dz)

                    if rc <= loop_L[n]:
                        diff = loop_L[n] - rc
                        if diff == 0.0:
                            diff = eps

                        An = rr * diff * np.exp(1.0 - (loop_L[n]*loop_L[n])/(diff*diff))
                        k_eff = k_norm / np.sqrt(Nloops)
                        val +=  k_norm * B0 * An / (r_cyl *r_cyl)

                a_phi[k, j, i] = val

    #Computing derivative - np.gradient,np.diff creates issues so writing derivatives manually 
    dr = np.empty_like(r)
    dr[0] = r[1] - r[0]
    dr[-1] = r[-1] - r[-2]
    for i in range(1, Nr-1):
        dr[i] = 0.5 * (r[i+1] - r[i-1])

    dth = np.empty_like(th)
    dth[0] = th[1] - th[0]
    dth[-1] = th[-1] - th[-2]
    for i in range(1, Nth-1):
        dth[i] = 0.5 * (th[i+1] - th[i-1])

    
    bbr = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    bbth = np.zeros((Nph, Nth, Nr), dtype=np.float64)
    bbph = np.zeros((Nph, Nth, Nr), dtype=np.float64)

    
    for k in prange(Nph):
        for j in range(Nth):
            sin_th = np.sin(th[j])

            for i in range(Nr):

                rr = r[i]

             
                if i == 0:
                    d_rA_dr = ((r[i+1]*a_phi[k,j,i+1]) - (r[i]*a_phi[k,j,i])) / dr[i]
                elif i == Nr-1:
                    d_rA_dr = ((r[i]*a_phi[k,j,i]) - (r[i-1]*a_phi[k,j,i-1])) / dr[i]
                else:
                    d_rA_dr = ((r[i+1]*a_phi[k,j,i+1]) - (r[i-1]*a_phi[k,j,i-1])) / (2*dr[i])

               
                if j == 0:
                    val_p = np.sin(th[j+1]) * a_phi[k,j+1,i]
                    val_0 = sin_th * a_phi[k,j,i]
                    d_sinA_dth = (val_p - val_0) / dth[j]
                elif j == Nth-1:
                    val_0 = sin_th * a_phi[k,j,i]
                    val_m = np.sin(th[j-1]) * a_phi[k,j-1,i]
                    d_sinA_dth = (val_0 - val_m) / dth[j]
                else:
                    val_p = np.sin(th[j+1]) * a_phi[k,j+1,i]
                    val_m = np.sin(th[j-1]) * a_phi[k,j-1,i]
                    d_sinA_dth = (val_p - val_m) / (2*dth[j])

                denom = rr * (sin_th + eps)

                bbr[k,j,i]  = d_sinA_dth / denom
                bbth[k,j,i] = -d_rA_dr / rr
                # bbph = 0 already

    return bbr, bbth, bbph




# def normalize_beta(bbr_bg, bbth_bg, bbr, bbth, bbph, pgas, r, th, target_beta, r_beta, target_theta):

#     i_th = np.argmin(np.abs(th - target_theta))
#     i_r  = np.argmin(np.abs(r - r_beta))

#     p_ref = pgas[0, i_th, i_r]

#     b_ref_sq = (bbr_bg[0,i_th,i_r]**2 +
#                 bbth_bg[0,i_th,i_r]**2)

#     Bnorm = np.sqrt(2 * p_ref / target_beta) / np.sqrt(b_ref_sq)

#     return (Bnorm)*bbr, (Bnorm)*bbth, (Bnorm)*bbph

# def normalize_beta(bbr_bg, bbth_bg, bbr, bbth, bbph,
#                    pgas, r, th, target_beta, r_beta, target_theta):

#     i_th = np.argmin(np.abs(th - target_theta))
#     i_r  = np.argmin(np.abs(r - r_beta))

#     Nph = bbr.shape[0]
#     Bnorm = np.zeros(Nph)

#     for k in range(Nph):
#         p_ref = pgas[0, i_th, i_r]

#         b_ref_sq = (bbr_bg[k, i_th, i_r]**2 +
#                     bbth_bg[k, i_th, i_r]**2)

#         Bnorm[k] = np.sqrt(2 * p_ref / target_beta) / np.sqrt(b_ref_sq + 1e-20)

#     # Apply per-phi normalization (broadcasting)
#     Bnorm = Bnorm[:, None, None]

    # return Bnorm * bbr, Bnorm * bbth, Bnorm * bbph

def normalize_beta(br_bg, bth_bg, bbr, bbth, bbph,
                   pgas, r, th, target_beta, r_beta, target_theta):

    i_th = np.argmin(np.abs(th - target_theta))
    i_r  = np.argmin(np.abs(r - r_beta))

    # Reference gas pressure (phi-independent)
    p_ref = pgas[0, i_th, i_r]

    # Compute B^2 at the reference location for all phi
    b_sq = (br_bg[:, i_th, i_r]**2 +
            bth_bg[:, i_th, i_r]**2)
            #  + bbph[:, i_th, i_r]**2)   # include if needed

    # Average over phi
    b_sq_avg = np.mean(b_sq)

    # Single normalization factor
    Bnorm = np.sqrt(2 * p_ref / target_beta) / np.sqrt(b_sq_avg)

    # Apply globally
    return Bnorm * bbr, Bnorm * bbth, Bnorm * bbph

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



    rho, pgas = compute_rho_pgas(r, th, kwargs)

    uur, uuth, uuph = compute_velocity(r, th,
                                       kwargs['uph_amp'],
                                       kwargs['r_min'])

 
    B0 = 1.0

    bbr_bg, bbth_bg, bbph_bg = compute_background_B(
        r, th, ph, B0 ,kwargs['r_min'],kwargs['Bph_no_flip']
    )


    rng = np.random.default_rng(162738)
    rmin_loops, rmax_loops = 1.0, 40.0
    th_min_loops, th_max_loops = np.pi/4, 3*np.pi/4
    ph_min_loops, ph_max_loops = 0.0, 2.0*np.pi

    u_r_loops = rng.uniform(0.0, 1.0, kwargs["Nloops"])
    loop_r = (rmin_loops**3 + u_r_loops * (rmax_loops**3 - rmin_loops**3))**(1/3)

    u_th_loops = rng.uniform(np.cos(th_max_loops), np.cos(th_min_loops), kwargs["Nloops"])
    loop_thc = np.arccos(u_th_loops)

    loop_phc = rng.uniform(ph_min_loops, ph_max_loops, kwargs["Nloops"])

    loop_xc = loop_r * np.sin(loop_thc) * np.cos(loop_phc)
    loop_yc = loop_r * np.sin(loop_thc) * np.sin(loop_phc)
    loop_zc = loop_r * np.cos(loop_thc)

    # loop_xc = 10.0
    # loop_yc = 0.0
    # loop_zc = 0.0

    # # loop_L  = rng.uniform(0.1, 0.3, kwargs["Nloops"])
    # alpha_min = 0.05   # fraction of radius
    # alpha_max = 0.5

    # scale = rng.uniform(alpha_min, alpha_max, kwargs["Nloops"])
    # loop_L = scale * loop_r

    loop_L  = rng.uniform(1.0, 1.2, kwargs["Nloops"])


    bbr_loop, bbth_loop, bbph_loop = compute_loop_field_numba(
        r, th, ph, B0,
        kwargs['Nloops'],
        loop_xc, loop_yc, loop_zc, loop_L, kwargs['k_norm']
    )
    # r_cyl = r[None, None, :] * np.sin(th[None, :, None])
     
    # bbr = bbr_bg
    # bbth = bbth_bg
    # bbph = bbph_bg

    bbr =  bbr_bg + bbr_loop
    bbth = bbth_bg + bbth_loop
    bbph = bbph_bg + bbph_loop
  
    bbr, bbth, bbph = normalize_beta(bbr,bbth,bbr,bbth,bbph,
        pgas, r, th,
        kwargs['target_beta'],
        kwargs['r_beta'],kwargs['target_theta']
    )



    # bbr = bbr_bg + (r_cyl)**(-2.0) * kwargs['k_norm']*bbr_loop
    # bbth = bbth_bg + (r_cyl)**(-2.0) * kwargs['k_norm']*bbth_loop
    # bbph = bbph_bg + (r_cyl)**(-2.0) * kwargs['k_norm']*bbph_loop

    # Bsq = bbr*bbr + bbth * bbth + bbph *bbph
    # plasma_beta = 2*pgas/(Bsq)
    # sigma = Bsq/rho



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
        # Bsq = b_0 * b0 + b_1 * b1 + b_2 * b2 + b_3 * b3
        # # eps=1e-20
        # plasma_beta = 2.0 * pgas / (Bsq)

    
    if kwargs['format'] == 'athdf':
        with h5py.File(kwargs['filename'], 'w') as f_out:

            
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
            f_out.create_dataset('prim', shape=(5,1,len(ph),len(th),len(r)), dtype=np.float32)
            f_out['prim'][0,0,...] = rho
            f_out['prim'][1,0,...] = pgas
            f_out['prim'][2,0,...] = uur
            f_out['prim'][3,0,...] = uuth
            f_out['prim'][4,0,...] = uuph
            # f_out['prim'][5,0,...] = Bsq
            # f_out['prim'][6,0,...] = plasma_beta
            # f_out['prim'][7,0,...] = sigma

            f_out.create_dataset('B', shape=(3,1,len(ph),len(th),len(r)), dtype=np.float32)
            f_out['B'][0,0,...] = bbr
            f_out['B'][1,0,...] = bbth
            f_out['B'][2,0,...] = bbph

   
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
            f_out.create_dataset('header/n_prim', data=8, dtype=np.int32)
            f_out.create_dataset('header/prim_names', data=('RHO','UU','U1','U2','U3','B1','B2','B3'),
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
            # data.append(plasma_beta)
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
            # data.append(plasma_beta)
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


if __name__ == '__main__':


  parser = argparse.ArgumentParser()


  parser.add_argument('filename', help='name of simulation data file to write')
  parser.add_argument('--format', default='athdf',
      help='file format (athdf, iharm3d, harm3d, harm3d_ext) to write')


  r_min = 2.0 * 25.0 ** (-1 / 75.0)
#   r_min = 4.0

  r_max = 2.0 * 25.0 ** (91.22 / 75.0)

  parser.add_argument('--r_min', type=float, default=r_min)
  parser.add_argument('--r_max', type=float, default=r_max)
  parser.add_argument('--n_r', type=int, default=256)
  parser.add_argument('--n_th', type=int, default=128)
  parser.add_argument('--n_ph', type=int, default=500)


  parser.add_argument('--model', type=str, default='bondi',
      choices=['bondi', 'simulation', 'cdaf'],
      help='density/pressure model')

  parser.add_argument('--rho_amp', type=float, default=1.0)
  parser.add_argument('--rho_r_power_bondi', type=float, default=1.5)
  parser.add_argument('--rho_r_power_simulation', type=float, default=1.0)

  parser.add_argument('--rho_th_scale', type=float, default=np.pi/4.0)
  parser.add_argument('--rho_floor', type=float, default=1.0e-8)


  parser.add_argument('--pgas_amp', type=float, default=0.1,
      help='(unused if model uses polytropic normalization)')
  parser.add_argument('--pgas_r_power_simulation', type=float, default=2.0)
  parser.add_argument('--pgas_th_scale', type=float, default=np.pi/4.0)
  parser.add_argument('--pgas_floor', type=float, default=1.0e-9)

  parser.add_argument('--gamma', type=float, default=4/3)
  parser.add_argument('--gamma_adi', type=float, default=13.0/9.0)
  parser.add_argument('--kappa', type=float, default=0.1)
  parser.add_argument('--power_law_index', type=float, default=0.5,
      help='power-law index for CDAF profile')


  r_isco = 6.0
  parser.add_argument('--r_isco', type=float, default=r_isco,
      help='ISCO radius for normalization')


  omega_isco = r_isco ** -1.5
  gamma_isco = (1.0 - 2.0 / r_isco - r_isco ** 2 * omega_isco ** 2) ** -0.5

  uph_r_power = 1.5
  uph_amp = gamma_isco * omega_isco * r_isco ** uph_r_power

  parser.add_argument('--uph_amp', type=float, default=uph_amp)
  parser.add_argument('--uph_r_power', type=float, default=uph_r_power)
  parser.add_argument('--uph_th_scale', type=float, default=np.pi/4.0)


  parser.add_argument('--Bph_amp', type=float, default=0.2)
  parser.add_argument('--Bph_r_power', type=float, default=2.0)
  parser.add_argument('--Bph_th_scale', type=float, default=np.pi/4.0)
  parser.add_argument('--Bph_no_flip', action='store_true')

  parser.add_argument('--Bz_amp', type=float, default=0.02)
  parser.add_argument('--Bz_R_power', type=float, default=0.625)

  # ============================================================
  # Magnetic loops (new)
  # ============================================================
  parser.add_argument('--Nloops', type=int, default=1,
      help='number of magnetic loops')

  parser.add_argument('--k_norm', type=float, default=1.0,
      help='loop field normalization factor')


  parser.add_argument('--target_beta', type=float, default=1.0,
      help='target plasma beta')

  parser.add_argument('--r_beta', type=float, default=10.0,
      help='radius for beta normalization')
  parser.add_argument('--target_theta', type=float, default=np.pi/4.0,
      help='theta for beta normalization')

  parser.add_argument('--cutoff_r_min', type=float, default=2.0)
  parser.add_argument('--cutoff_r_max', type=float, default=500.0)
  parser.add_argument('--cutoff_th_min', type=float, default=np.pi/16.0)

  parser.add_argument('--pot_rho_cutoff', type=float, default=0.2)


  parser.add_argument('--pert_amp', type=float, default=0.2)
  parser.add_argument('--pert_n_r', type=float, default=3.0)
  parser.add_argument('--pert_n_th', type=float, default=2.0)
  parser.add_argument('--pert_n_ph', type=int, default=4)


  args = parser.parse_args()
  main(**vars(args))

  end = time.time()
  print(f"Execution time: {end - start} seconds")