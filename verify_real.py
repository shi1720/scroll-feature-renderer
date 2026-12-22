"""Compare published scroll feature projections to independent dense interpolation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter
import zarr

from render_features import ChunkSource, FeatureVolume, Mesh, render

BUCKET = 'https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/resolve/'
PHERC0841 = BUCKET + 'PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr'
PHERC0139 = BUCKET + 'pherc0139-9362-l0-dinovol640k/z5024-5216.zarr'
CASES = {
    'w00': (PHERC0841, '841', 'ink', 9.366, (.5, .5), None),
    'grown-a': (PHERC0841, '841', 'dense', 9.366, (.25, .45), None),
    'grown-b': (PHERC0841, '841', 'tokens_unit', 9.366, (.73, .6), None),
    'w035': (PHERC0139, '139', 'ink', 9.362, (.5, .5), (5038, 5202)),
}
MESH_BASE = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
MESH_PATHS = {
    'w00': 'PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz',
    'grown-a': 'PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz',
    'grown-b': 'PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20250821151531-9.366um.tifxyz',
    'w035': 'PHerc0139/segments/20260317000000-w035_2026031718/mesh/20260317000000-on-20250728140407-9.362um.tifxyz',
}
MESH_FILES = ('x.tif', 'y.tif', 'z.tif', 'meta.json')


def region(mesh, fraction, band, shape, step):
    # Choose by registered geometry before examining any embedding outputs.
    filter_shape = (2 * np.ceil((np.asarray(shape)-1) * step / 2 * mesh.scale).astype(int) + 1).tolist()
    eligible = minimum_filter(mesh.valid, filter_shape, mode='constant')
    if band:
        z = mesh.coords[..., 0]
        min_z = minimum_filter(z, filter_shape, mode='nearest')
        max_z = -minimum_filter(-z, filter_shape, mode='nearest')
        eligible &= (min_z >= band[0]) & (max_z <= band[1])
    nodes = np.argwhere(eligible)
    if not len(nodes):
        raise ValueError('Could not find a geometrically valid window')
    goal = np.asarray(fraction) * np.asarray(mesh.valid.shape)
    chosen = nodes[np.sum((nodes-goal)**2, axis=1).argmin()]
    return np.rint(chosen / mesh.scale - (np.asarray(shape)-1) * step/2).astype(int).tolist()


def dense_reference(volume, coordinates, valid):
    lattice = (coordinates[valid] - volume.origin - (volume.stride-1)/2) / volume.stride
    lo = np.floor(lattice.min(axis=0)).astype(int)
    hi = np.floor(lattice.max(axis=0)).astype(int) + 2
    assert (lo >= 0).all() and (hi <= volume.shape).all()
    bounds = tuple(slice(a,b) for a,b in zip(lo,hi))
    q = zarr.open_array(str(volume.source.cache / volume.feature), mode='r')[bounds]
    scale = zarr.open_array(str(volume.source.cache / (volume.feature+'_scale')), mode='r')[bounds]
    vector = q.astype(np.float32) * scale.astype(np.float32)[..., None]
    address = (lattice - lo).T
    active = np.any(q != 0, axis=-1) & (scale > 0) & np.isfinite(scale)
    weight = map_coordinates(active.astype(np.float32), address, order=1)
    fields = [map_coordinates(vector[..., channel], address, order=1) for channel in range(volume.channels)]
    reference = np.stack(fields, axis=1)
    norms = np.linalg.norm(reference, axis=1)
    good = (weight > 1-1e-6) & (norms > 1e-6)
    reference[good] /= norms[good, None]
    reference[~good] = 0
    return reference, good, weight, q.nbytes + scale.nbytes


def check(root, names):
    inputs = root / 'fixtures'
    reports = []
    for name in names:
        source, dataset, feature, voxel_um, fraction, band = CASES[name]
        directory = inputs / name
        mesh_url = MESH_BASE + MESH_PATHS[name]
        download = ChunkSource(mesh_url, directory)
        for key in MESH_FILES:
            if download.get(key, 20_000_000) is None:
                raise ValueError(f'Missing published mesh file: {mesh_url}/{key}')
        mesh = Mesh(directory)
        reader = ChunkSource(source, root / (f'cache-{dataset}'))
        volume = FeatureVolume(reader, feature)
        shape = (32, 32) if band else (48, 48)
        step, offsets = 4, [-4*voxel_um,0,4*voxel_um]
        origin = region(mesh, fraction, band, shape, step)
        output = root / f'{name}-projection.zarr'
        start = monotonic()
        render(mesh, volume, output, origin, shape, step, offsets, voxel_um, mesh_level=0, tile=32)
        elapsed = monotonic() - start
        coordinates, geometry = mesh.coordinates(origin, shape, step, np.asarray(offsets) / voxel_um, 1)
        want, ref_valid, support, reference_bytes = dense_reference(volume, coordinates, geometry)
        projected = zarr.open_group(str(output), mode='r')
        got = projected['features'][:]
        valid = projected['valid'][:]
        np.testing.assert_array_equal(valid[geometry], ref_valid)
        np.testing.assert_allclose(projected['coverage'][:][geometry], support, atol=2e-6, rtol=0)
        np.testing.assert_allclose(got[geometry], want, atol=2e-6, rtol=0)
        assert valid.mean() > .9 and (got[~valid] == 0).all()
        np.testing.assert_allclose(np.linalg.norm(got[valid], axis=-1), 1, atol=2e-6, rtol=0)
        pair = valid[0] & valid[2]
        report = {'region': name, 'feature': feature, 'source': source, 'ct_volume': volume.ct_volume,
                  'mesh_url': mesh_url,
                  'mesh_coordinate_sha256': {key:sha256((directory/key).read_bytes()).hexdigest() for key in MESH_FILES},
                  'registered_crop_origin_yx': origin, 'step_uv_voxels': step, 'offsets_um': offsets,
                  'output_shape': list(got.shape), 'valid_vectors': int(valid.sum()),
                  'max_difference_from_scipy': float(np.abs(got[geometry] - want).max()),
                  'near_far_offset_cosine_median': float(np.median(np.sum(got[0][pair]*got[2][pair], axis=1))),
                  'render_seconds_including_cache_misses': round(elapsed, 3), 'dense_reference_bbox_storage_bytes': reference_bytes,
                  'chunks': volume.read_stats}
        reports.append(report)
        print(json.dumps(report), flush=True)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument('cases', nargs='+', choices=CASES)
    args = parser.parse_args()
    result = check(args.workdir, args.cases)
    (args.workdir / ('evidence-'+'-'.join(args.cases)+'.json')).write_text(json.dumps(result, indent=2)+'\n')
