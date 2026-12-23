#! /usr/bin/env python
"""
Script for generating mock data to be read by Blacklight.

Supported formats:
  - athdf: Athena++ HDF5 format
"""

import argparse
import numpy as np
import h5py


def make_grid(r_min, r_max, n_r, n_th, n_ph):
    lr_min = np.log(r_min)
    lr_max = np.log(r_max)

    lrf, _ = np.linspace(lr_min, lr_max, n_r + 1, retstep=True)
    rf = np.exp(lrf)

    thf, _ = np.linspace(0.0, np.pi, n_th + 1, retstep=True)
    phf, _ = np.linspace(0.0, 2.0 * np.pi, n_ph + 1, retstep=True)

    r = 0.5 * (rf[:-1] + rf[1:])
    th = 0.5 * (thf[:-1] + thf[1:])
    ph = 0.5 * (phf[:-1] + phf[1:])

    return rf, thf, phf, r, th, ph


def split_indices(n_total, n_block):
    if n_total % n_block != 0:
        raise ValueError(
            f"Grid size {n_total} must be divisible by meshblock size {n_block}."
        )
    starts = list(range(0, n_total, n_block))
    return [(s, s + n_block) for s in starts]


def compute_block_fields(r, th, ph, kwargs):
    """
    Compute primitive and magnetic fields for one mesh block.
    Output arrays have shape (nph, nth, nr).
    """
    R = r[None, None, :]
    TH = th[None, :, None]
    PH = ph[:, None, None]

    # Density and pressure
    rho = kwargs['rho_amp'] * R ** (-kwargs['rho_r_power'])
    pgas = kwargs['pgas_amp'] * R ** (-kwargs['pgas_r_power'])

    # Velocities
    uur = np.zeros_like(rho)
    uuth = np.zeros_like(rho)
    uuph = kwargs['uph_amp'] * R ** (-kwargs['uph_r_power'])

    # Cylindrical radius with inner cutoff
    rr = np.maximum(R * np.sin(TH), kwargs['cutoff_r_min'])

    # Magnetic field
    bbz = kwargs['Bz_amp'] * rr ** (-kwargs['Bz_R_power'])
    bbr = np.cos(TH) * bbz * np.ones_like(PH)
    bbth = -np.sin(TH) / np.maximum(R, 1e-20) * bbz * np.ones_like(PH)
    bbph = (
        0.0
        * kwargs['Bph_amp']
        * R ** (-kwargs['Bph_r_power'])
        * np.exp(-np.abs(TH - np.pi / 2.0) / kwargs['Bph_th_scale'])
        * np.ones_like(PH)
    )

    if not kwargs['Bph_no_flip']:
        bbph *= np.where(th > np.pi / 2.0, -1.0, 1.0)[None, :, None]

    return rho, pgas, uur, uuth, uuph, bbr, bbth, bbph


def main(**kwargs):
    rf, thf, phf, r, th, ph = make_grid(
        kwargs['r_min'], kwargs['r_max'], kwargs['n_r'], kwargs['n_th'], kwargs['n_ph']
    )

    # Meshblock layout
    mb_r = kwargs['meshblock_n_r']
    mb_th = kwargs['meshblock_n_th']
    mb_ph = kwargs['meshblock_n_ph']

    r_blocks = split_indices(kwargs['n_r'], mb_r)
    th_blocks = split_indices(kwargs['n_th'], mb_th)
    ph_blocks = split_indices(kwargs['n_ph'], mb_ph)

    nblocks_r = len(r_blocks)
    nblocks_th = len(th_blocks)
    nblocks_ph = len(ph_blocks)
    nblocks = nblocks_r * nblocks_th * nblocks_ph

    if kwargs['format'] != 'athdf':
        raise NotImplementedError("This rewrite focuses on athdf output with mesh blocks.")

    with h5py.File(kwargs['filename'], 'w') as f_out:
        # File-level attributes
        f_out.attrs.create('NumCycles', 0, dtype=np.int32)
        f_out.attrs.create('Time', 0.0, dtype=np.float32)
        f_out.attrs.create('Coordinates', 'kerr-schild', dtype='|S11')
        f_out.attrs.create(
            'RootGridX1',
            (rf[0], rf[-1], (rf[-1] / rf[0]) ** (1.0 / len(r))),
            dtype=np.float32,
        )
        f_out.attrs.create('RootGridX2', (thf[0], thf[-1], 1.0), dtype=np.float32)
        f_out.attrs.create('RootGridX3', (phf[0], phf[-1], 1.0), dtype=np.float32)
        f_out.attrs.create('RootGridSize', (len(r), len(th), len(ph)), dtype=np.int32)
        f_out.attrs.create('NumMeshBlocks', nblocks, dtype=np.int32)
        f_out.attrs.create('MeshBlockSize', (mb_r, mb_th, mb_ph), dtype=np.int32)
        f_out.attrs.create('MaxLevel', 0, dtype=np.int32)
        f_out.attrs.create('NumVariables', [5, 3], dtype=np.int32)
        f_out.attrs.create('DatasetNames', ['prim', 'B'], dtype='|S21')
        f_out.attrs.create(
            'VariableNames',
            ['rho', 'press', 'vel1', 'vel2', 'vel3', 'Bcc1', 'Bcc2', 'Bcc3'],
            dtype='|S21',
        )

        # Block index arrays
        f_out.create_dataset('Levels', data=np.zeros(nblocks, dtype=np.int32), dtype=np.int32)
        f_out.create_dataset('LogicalLocations', shape=(nblocks, 3), dtype=np.int64)

        # Coordinate datasets per block
        f_out.create_dataset('x1f', shape=(nblocks, mb_r + 1), dtype=np.float32)
        f_out.create_dataset('x2f', shape=(nblocks, mb_th + 1), dtype=np.float32)
        f_out.create_dataset('x3f', shape=(nblocks, mb_ph + 1), dtype=np.float32)
        f_out.create_dataset('x1v', shape=(nblocks, mb_r), dtype=np.float32)
        f_out.create_dataset('x2v', shape=(nblocks, mb_th), dtype=np.float32)
        f_out.create_dataset('x3v', shape=(nblocks, mb_ph), dtype=np.float32)

        # Cell data per block
        f_out.create_dataset(
            'prim',
            shape=(5, nblocks, mb_ph, mb_th, mb_r),
            dtype=np.float32,
        )
        f_out.create_dataset(
            'B',
            shape=(3, nblocks, mb_ph, mb_th, mb_r),
            dtype=np.float32,
        )

        block_id = 0
        for ipb, (p0, p1) in enumerate(ph_blocks):
            phf_blk = phf[p0:p1 + 1]
            ph_blk = ph[p0:p1]

            for ithb, (t0, t1) in enumerate(th_blocks):
                thf_blk = thf[t0:t1 + 1]
                th_blk = th[t0:t1]

                for irb, (r0, r1) in enumerate(r_blocks):
                    rf_blk = rf[r0:r1 + 1]
                    r_blk = r[r0:r1]

                    # Store logical block location
                    f_out['LogicalLocations'][block_id, :] = (irb, ithb, ipb)

                    # Store coordinates for this block
                    f_out['x1f'][block_id, :] = rf_blk.astype(np.float32)
                    f_out['x2f'][block_id, :] = thf_blk.astype(np.float32)
                    f_out['x3f'][block_id, :] = phf_blk.astype(np.float32)
                    f_out['x1v'][block_id, :] = r_blk.astype(np.float32)
                    f_out['x2v'][block_id, :] = th_blk.astype(np.float32)
                    f_out['x3v'][block_id, :] = ph_blk.astype(np.float32)

                    # Compute fields for this block
                    rho, pgas, uur, uuth, uuph, bbr, bbth, bbph = compute_block_fields(
                        r_blk, th_blk, ph_blk, kwargs
                    )

                    # Write cell data
                    f_out['prim'][0, block_id, ...] = rho.astype(np.float32)
                    f_out['prim'][1, block_id, ...] = pgas.astype(np.float32)
                    f_out['prim'][2, block_id, ...] = uur.astype(np.float32)
                    f_out['prim'][3, block_id, ...] = uuth.astype(np.float32)
                    f_out['prim'][4, block_id, ...] = uuph.astype(np.float32)

                    f_out['B'][0, block_id, ...] = bbr.astype(np.float32)
                    f_out['B'][1, block_id, ...] = bbth.astype(np.float32)
                    f_out['B'][2, block_id, ...] = bbph.astype(np.float32)

                    block_id += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('filename', help='name of simulation data file to write')
    parser.add_argument('--format', default='athdf',
                        help='file format (athdf) to write')

    # Grid size
    r_min = 2.0 * 25.0 ** (-1.0 / 75.0)
    r_max = 2.0 * 25.0 ** (76.0 / 75.0)
    parser.add_argument('--r_min', type=float, default=r_min)
    parser.add_argument('--r_max', type=float, default=r_max)
    parser.add_argument('--n_r', type=int, default=1000)
    parser.add_argument('--n_th', type=int, default=1000)
    parser.add_argument('--n_ph', type=int, default=500)

    # Meshblock size
    parser.add_argument('--meshblock_n_r', type=int, default=100)
    parser.add_argument('--meshblock_n_th', type=int, default=100)
    parser.add_argument('--meshblock_n_ph', type=int, default=50)

    # Fluid parameters
    parser.add_argument('--rho_amp', type=float, default=1.0)
    parser.add_argument('--rho_r_power', type=float, default=0.5)
    parser.add_argument('--pgas_amp', type=float, default=0.1)
    parser.add_argument('--pgas_r_power', type=float, default=1.25)

    # Velocity parameters
    r_isco = 6.0
    omega_isco = r_isco ** -1.5
    gamma_isco = (1.0 - 2.0 / r_isco - r_isco ** 2 * omega_isco ** 2) ** -0.5
    uph_r_power = 1.5
    uph_amp = gamma_isco * omega_isco * r_isco ** uph_r_power

    parser.add_argument('--uph_amp', type=float, default=uph_amp)
    parser.add_argument('--uph_r_power', type=float, default=uph_r_power)

    # Magnetic field parameters
    parser.add_argument('--Bph_amp', type=float, default=0.2)
    parser.add_argument('--Bph_r_power', type=float, default=1.75)
    parser.add_argument('--Bph_th_scale', type=float, default=np.pi / 8.0)
    parser.add_argument('--Bph_no_flip', action='store_true')
    parser.add_argument('--Bz_amp', type=float, default=0.02)
    parser.add_argument('--Bz_R_power', type=float, default=0.625)

    # Cutoff parameters
    parser.add_argument('--cutoff_r_min', type=float, default=2.0)
    parser.add_argument('--cutoff_r_max', type=float, default=50.0)
    parser.add_argument('--cutoff_th_min', type=float, default=np.pi / 16.0)

    args = parser.parse_args()
    main(**vars(args))