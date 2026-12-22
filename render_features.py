"""Project quantized DINOVOL Zarr features onto a registered tifxyz surface."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import tempfile
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import numcodecs
import tifffile
import zarr


CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=np.int64)
FEATURES = ('ink', 'dense', 'tokens_unit')


class ChunkSource:
    def __init__(self, source, cache=None):
        self.source = str(source).rstrip('/')
        self.remote = self.source.startswith('https://')
        if self.remote and cache is None:
            raise ValueError('An HTTPS source requires a cache directory')
        self.cache = Path(cache) if self.remote else Path(self.source)
        if self.remote:
            self.cache.mkdir(parents=True, exist_ok=True)
            manifest = self.cache / '.source-url'
            try:
                with manifest.open('x') as handle:
                    handle.write(self.source + '\n')
            except FileExistsError:
                if manifest.read_text().strip() != self.source:
                    raise ValueError('Use a separate cache directory for each source')

    def get(self, key, limit):
        cache_path = self.cache / key
        if cache_path.is_file():
            data = cache_path.read_bytes()
            if len(data) > limit:
                raise ValueError(f'Oversized cached Zarr object: {key}')
            return data
        if not self.remote:
            return None
        try:
            with urlopen(f'{self.source}/{key}', timeout=25) as response:
                data = response.read(limit + 1)
        except HTTPError as error:
            if error.code == 404:
                return None
            raise
        if not data or len(data) > limit:
            raise ValueError(f'Empty or oversized Zarr object: {key}')
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as out:
            out.write(data)
            temp = Path(out.name)
        try:
            temp.replace(cache_path)
        finally:
            temp.unlink(missing_ok=True)
        return data


class FeatureVolume:
    def __init__(self, source, feature):
        self.source = source
        self.feature = feature
        attrs_payload = source.get('.zattrs', 1_048_576)
        if attrs_payload is None:
            raise ValueError('Source is missing the DINOVOL root attributes')
        attrs = json.loads(attrs_payload)
        if attrs.get('level') != 0:
            raise ValueError('This renderer accepts DINOVOL embeddings of level-0 CT')
        frame = attrs['outputs'][feature]
        self.ct_volume = attrs['volume']
        self.origin = np.asarray(frame['origin_zyx'], dtype=np.float64)
        self.stride = np.asarray(frame['step_zyx'], dtype=np.float64)
        if not (self.origin.shape == self.stride.shape == (3,) and np.isfinite(self.origin).all()
                and np.isfinite(self.stride).all() and (self.stride >= 1).all()):
            raise ValueError('DINOVOL metadata has an unsupported feature origin or stride')
        names = (feature, feature + '_scale')
        self.meta = []
        for name in names:
            payload = source.get(f'{name}/.zarray', 65536)
            if payload is None:
                raise ValueError(f'Zarr array metadata missing for {name}')
            meta = json.loads(payload)
            if (meta['zarr_format'] != 2 or meta['order'] != 'C' or meta['fill_value'] != 0 or meta['filters']):
                raise ValueError(f'Unsupported Zarr encoding for {name}')
            self.meta.append(meta)
        vectors, scales = self.meta
        self.shape = np.array(vectors['shape'][:3], dtype=np.int64)
        self.chunk = np.array(vectors['chunks'][:3], dtype=np.int64)
        self.channels = vectors['shape'][3]
        if (vectors['shape'] != frame['shape_zyxc'] or scales['shape'] != vectors['shape'][:3]
                or scales['chunks'] != vectors['chunks'][:3]
                or vectors['chunks'][3] != self.channels or np.dtype(vectors['dtype']) != np.int8
                or np.dtype(scales['dtype']).kind != 'f'):
            raise ValueError('Expected spatial Zarr chunks with all int8 channels and one float scale per vector')
        self.cache = OrderedDict()
        self.read_stats = {'requested_chunk_pairs': 0, 'cache_hits': 0, 'absent_pairs': 0}

    def _key(self, axis_chunk, scales):
        name = self.feature + ('_scale' if scales else '')
        separator = self.meta[scales].get('dimension_separator', '.')
        coordinates = axis_chunk if scales else (*axis_chunk, 0)
        return name + '/' + separator.join(map(str, coordinates))

    def _chunk_pair(self, axis_chunk):
        blocks = []
        for scales, meta in enumerate(self.meta):
            dtype = np.dtype(meta['dtype'])
            expected = math.prod(meta['chunks']) * dtype.itemsize
            key = self._key(axis_chunk, scales)
            compressed = self.source.get(key, expected * 2 + 65536)
            if compressed is None:
                blocks.append(None)
                continue
            codec = numcodecs.get_codec(meta['compressor']) if meta['compressor'] else None
            decoded = codec.decode(compressed) if codec else compressed
            data = np.frombuffer(decoded, dtype=dtype)
            if data.nbytes != expected:
                raise ValueError(f'Unexpected decoded size: {key}')
            blocks.append(data.reshape(meta['chunks']))
        if all(block is None for block in blocks):
            return None
        if any(block is None for block in blocks):
            raise ValueError(f'Partial feature/scale pair: {axis_chunk}')
        return tuple(blocks)

    def gather(self, positions):
        buckets = positions // self.chunk
        keys, groups = np.unique(buckets, axis=0, return_inverse=True)
        ordered = np.argsort(groups, kind='stable')
        split = np.flatnonzero(np.diff(groups[ordered])) + 1
        values = np.zeros((len(positions), self.channels), dtype=np.float32)
        support = np.zeros(len(positions), dtype=bool)
        items = [(tuple(key.tolist()), idx) for key, idx in zip(keys, np.split(ordered, split))]
        missing = [key for key, _ in items if key not in self.cache]
        with ThreadPoolExecutor(max_workers=4) as pool:
            fresh = dict(zip(missing, pool.map(self._chunk_pair, missing)))
        self.read_stats['requested_chunk_pairs'] += len(fresh)
        self.read_stats['absent_pairs'] += sum(pair is None for pair in fresh.values())
        for key, idx in items:
            if key in self.cache:
                self.read_stats['cache_hits'] += 1
                self.cache.move_to_end(key)
                pair = self.cache[key]
            else:
                pair = self.cache[key] = fresh[key]
            if pair is not None:
                offsets = tuple((positions[idx] % self.chunk).T)
                q, scales = pair[0][offsets], pair[1][offsets].astype(np.float32)
                good = np.isfinite(scales) & (scales > 0) & np.any(q != 0, axis=1)
                support[idx[good]] = True
                values[idx[good]] = q[good] * scales[good, None]
        while len(self.cache) > 12:
            self.cache.popitem(last=False)
        return values, support

    def sample(self, coordinates, geometry_valid):
        points = coordinates[geometry_valid]
        result = np.zeros((*geometry_valid.shape, self.channels), dtype=np.float32)
        coverage = np.zeros(geometry_valid.shape, dtype=np.float32)
        if not len(points):
            return result, coverage
        lattice = (points - self.origin - (self.stride - 1) / 2) / self.stride
        start = np.floor(lattice).astype(np.int64)
        fractions = lattice - start
        vertices = start[:, None, :] + CORNERS[None, :, :]
        weights = np.where(CORNERS[None, :, :] != 0, fractions[:, None, :], 1 - fractions[:, None, :]).prod(-1)
        eligible = ((vertices >= 0) & (vertices < self.shape)).all(-1) & (weights > 0)
        if not eligible.any():
            return result, coverage
        data, present = self.gather(vertices[eligible])
        vector = np.zeros((len(points), 8, self.channels), dtype=np.float32)
        vector[eligible] = data
        available = np.zeros(weights.shape, dtype=bool)
        available[eligible] = present
        mixture = np.einsum('ij,ijc->ic', weights.astype(np.float32), vector)
        covered = (weights * available).sum(1)
        norms = np.linalg.norm(mixture, axis=1)
        valid = (covered > 1 - 1e-6) & (norms > 1e-6)
        normalized = np.zeros_like(mixture)
        normalized[valid] = mixture[valid] / norms[valid, None]
        result[geometry_valid] = normalized
        coverage[geometry_valid] = covered
        return result, coverage


class Mesh:
    def __init__(self, folder):
        self.meta = json.loads((folder / 'meta.json').read_text())
        self.scale = np.asarray(self.meta['scale'][::-1], dtype=np.float64)
        if self.scale.shape != (2,) or not (np.isfinite(self.scale) & (self.scale > 0)).all():
            raise ValueError('Expected positive tifxyz [x, y] scale')
        self.coords = np.stack([tifffile.imread(folder / f'{axis}.tif') for axis in 'zyx'], axis=-1).astype(np.float32)
        if self.coords.ndim != 3 or min(self.coords.shape[:2]) < 2:
            raise ValueError('Expected a 2D tifxyz grid at least two nodes wide and high')
        self.valid = (np.isfinite(self.coords) & (self.coords >= 0)).all(axis=-1)
        mask = folder / 'mask.tif'
        if mask.exists():
            mask_image = tifffile.imread(mask)
            if mask_image.shape != self.valid.shape:
                raise ValueError('Tifxyz mask dimensions differ from its coordinates')
            self.valid &= mask_image == 255

    def coordinates(self, origin, shape, step, offsets, mesh_to_native):
        v, u = np.meshgrid(*[(start + np.arange(size) * step) * scale
                             for start, size, scale in zip(origin, shape, self.scale)], indexing='ij')
        last_v, last_u = np.asarray(self.valid.shape) - 1
        inside = (u >= 0) & (v >= 0) & (u <= last_u) & (v <= last_v)
        r = np.clip(np.floor(v).astype(int), 0, last_v - 1)
        c = np.clip(np.floor(u).astype(int), 0, last_u - 1)
        dv, du = np.clip(v - r, 0, 1), np.clip(u - c, 0, 1)
        weights = np.stack([(1-dv)*(1-du), (1-dv)*du, dv*(1-du), dv*du], axis=-1)
        indices = (r, r, r+1, r+1), (c, c+1, c, c+1)
        vertices = np.stack([self.coords[y, x] for y, x in zip(*indices)], axis=-2)
        nodes_ok = np.stack([self.valid[y, x] for y, x in zip(*indices)], axis=-1)
        safe = np.where(nodes_ok[..., None], vertices, 0)
        center = np.einsum('...i,...ic->...c', weights, safe) * mesh_to_native
        valid = inside & np.all(nodes_ok | (weights <= 1e-9), axis=-1)
        # Derivatives of the local bilinear patch, converted to its XYZ normal in ZYX order.
        a, b, c, d = np.moveaxis(safe, -2, 0)
        tangent_u = (b-a) * (1-dv[..., None]) + (d-c) * dv[..., None]
        tangent_v = (c-a) * (1-du[..., None]) + (d-b) * du[..., None]
        normal = np.cross(tangent_v, tangent_u)
        length = np.linalg.norm(normal, axis=-1)
        normal /= np.maximum(length, 1e-12)[..., None]
        normal_valid = nodes_ok.all(axis=-1) & (length > 1e-12)
        offsets = np.asarray(offsets)
        coordinates = center[None] + offsets[:, None, None, None] * normal[None]
        return coordinates, valid[None] & ((offsets[:, None, None] == 0) | normal_valid[None])


def render(mesh, volume, output, origin, shape, step, offsets, voxel_um, mesh_level, tile=64):
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='surface-tiles-') as directory:
        stage = Path(directory) / 'render.zarr'
        group = zarr.open_group(str(stage), mode='w', zarr_format=2)
        dims = (len(offsets), *shape)
        chunks = (1, min(shape[0], tile), min(shape[1], tile))
        f = group.create_array('features', shape=(*dims, volume.channels), chunks=(*chunks, volume.channels), dtype='f4')
        support = group.create_array('coverage', shape=dims, chunks=chunks, dtype='f4')
        valid = group.create_array('valid', shape=dims, chunks=chunks, dtype='bool')
        group.attrs.update({'feature': volume.feature, 'origin_yx': origin, 'step_uv': step, 'offsets_um': offsets,
                            'native_voxel_um': voxel_um, 'mesh_level': mesh_level,
                            'source_ct_volume': volume.ct_volume, 'feature_origin_zyx': volume.origin.tolist(),
                            'feature_stride_zyx': volume.stride.tolist(), 'axis_order': ['offset', 'y', 'x', 'channel']})
        normalized_offsets = np.asarray(offsets) / voxel_um
        for y in range(0, shape[0], tile):
            for x in range(0, shape[1], tile):
                h, w = min(tile, shape[0] - y), min(tile, shape[1] - x)
                coordinates, geometry = mesh.coordinates((origin[0]+y*step, origin[1]+x*step), (h,w), step,
                                                        normalized_offsets, 2.0 ** mesh_level)
                values, weight = volume.sample(coordinates, geometry)
                window = (slice(None), slice(y,y+h), slice(x,x+w))
                f[window] = values
                support[window] = weight
                valid[window] = (weight > 1 - 1e-6) & np.any(values != 0, axis=-1)
        group.attrs['chunk_reads'] = volume.read_stats
        stage.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('embedding_zarr')
    parser.add_argument('tifxyz', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cache', type=Path, help='Directory to cache compressed chunks from one HTTPS dataset')
    parser.add_argument('--feature', choices=FEATURES, default='ink')
    parser.add_argument('--origin', type=int, nargs=2, default=(0, 0), metavar=('Y', 'X'))
    parser.add_argument('--shape', type=int, nargs=2, required=True, metavar=('H', 'W'))
    parser.add_argument('--step', type=float, default=4)
    parser.add_argument('--offsets-um', type=float, nargs='+', default=[0])
    parser.add_argument('--voxel-um', type=float, required=True)
    parser.add_argument('--volume-id', required=True, help='ID of the level-0 scan volume to which the tifxyz is registered')
    parser.add_argument('--mesh-level', type=int, default=0)
    args = parser.parse_args()
    if min(args.shape) <= 0 or len(args.offsets_um) > 9 or not all(map(math.isfinite, args.offsets_um)):
        parser.error('Expected positive dimensions and at most nine finite offsets')
    if not (math.isfinite(args.step) and args.step > 0 and math.isfinite(args.voxel_um) and args.voxel_um > 0
            and 0 <= args.mesh_level <= 12):
        parser.error('Expected positive step and voxel size and a mesh level between 0 and 12')
    volume = FeatureVolume(ChunkSource(args.embedding_zarr, args.cache), args.feature)
    if not Path(volume.ct_volume).name.startswith(args.volume_id + '-'):
        parser.error('The mesh volume ID does not match the DINOVOL source CT volume')
    render(Mesh(args.tifxyz), volume, args.output, args.origin, args.shape, args.step,
           args.offsets_um, args.voxel_um, args.mesh_level)


if __name__ == '__main__':
    main()
