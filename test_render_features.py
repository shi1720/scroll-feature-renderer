import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile
import zarr

from render_features import ChunkSource, FeatureVolume, Mesh, render


class RendererTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.mesh_path = self.root / 'plane.tifxyz'
        self.mesh_path.mkdir()
        rows, columns = np.indices((4, 4), dtype=np.float32)
        tifffile.imwrite(self.mesh_path / 'z.tif', np.full(rows.shape, 13.5, dtype=np.float32))
        tifffile.imwrite(self.mesh_path / 'y.tif', 1.5 + rows * 4)
        tifffile.imwrite(self.mesh_path / 'x.tif', 1.5 + columns * 4)
        (self.mesh_path / 'meta.json').write_text(json.dumps({'scale':[.25,.25]}))
        self.embeddings = self.root / 'embeddings.zarr'
        group = zarr.open_group(str(self.embeddings), mode='w', zarr_format=2)
        group.attrs.update({'level':0, 'volume':'synthetic-1.0um.zarr', 'outputs':{
            'ink':{'step_zyx':[4,4,4], 'origin_zyx':[4,0,0], 'shape_zyxc':[4,4,4,2]}}})
        shape, chunks = (4,4,4), (2,2,2)
        vectors = group.create_array('ink', shape=(*shape,2), chunks=(*chunks,2), dtype='i1')
        scales = group.create_array('ink_scale', shape=shape, chunks=chunks, dtype='f2')
        vectors[..., 0] = np.broadcast_to(np.arange(1, 5, dtype=np.int8), shape)
        vectors[..., 1] = 1
        scales[:] = .125
        self.volume = FeatureVolume(ChunkSource(self.embeddings), 'ink')

    def test_quantization_and_lattice_origin(self):
        points = np.array([[5.5, 1.5, 5.5], [9.5, 1.5, 7.5]], dtype=np.float32)
        data, coverage = self.volume.sample(points, np.array([True, True]))
        expected = np.array([[2, 1], [2.5, 1]], dtype=np.float32)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(data, expected, atol=1e-7)
        np.testing.assert_array_equal(coverage, [1, 1])

    def test_offsets_move_along_positive_z_normal(self):
        mesh = Mesh(self.mesh_path)
        coordinates, valid = mesh.coordinates([2, 2], [2, 2], 4, [-4, 0, 4], 1)
        np.testing.assert_array_equal(coordinates[:, 0, 0], [[9.5,3.5,3.5], [13.5,3.5,3.5], [17.5,3.5,3.5]])
        self.assertTrue(valid.all())

    def test_mask_does_not_interpolate_through_missing_nodes(self):
        mask = np.full((4,4),255,dtype=np.uint8)
        mask[0,0] = 0
        tifffile.imwrite(self.mesh_path / 'mask.tif',mask)
        mesh = Mesh(self.mesh_path)
        _, valid = mesh.coordinates([2,2],[2,2],4,[0,4],1)
        self.assertFalse(valid[:,0,0].any())
        self.assertTrue(valid[:,1,1].all())

    def test_sparse_boundary_marks_partial_vector_coverage(self):
        group = zarr.open_group(str(self.embeddings), mode='a')
        group['ink_scale'][1,1,1] = 0
        points = np.array([[7.5,3.5,3.5], [9.5,5.5,5.5], [-100,0,0]])
        values, coverage = self.volume.sample(points,np.array([True,True,True]))
        np.testing.assert_array_equal(coverage,[.875,0,0])
        self.assertFalse(values.any())

    def test_missing_chunk_pair_and_partial_storage_are_distinguished(self):
        vector = self.embeddings / 'ink/1.1.1.0'
        scale = self.embeddings / 'ink_scale/1.1.1'
        vector.unlink()
        with self.assertRaisesRegex(ValueError,'Partial feature/scale pair'):
            self.volume.sample(np.array([[17.5,13.5,13.5]]),np.array([True]))
        scale.unlink()
        values, coverage = self.volume.sample(np.array([[17.5,13.5,13.5]]),np.array([True]))
        self.assertFalse(values.any())
        self.assertFalse(coverage.any())

    def test_normal_entrypoint_writes_tiled_zarr_and_preserves_existing(self):
        path = self.root / 'projected.zarr'
        mesh = Mesh(self.mesh_path)
        render(mesh,self.volume,path,[0,0],[3,3],4,[0],1,0,tile=2)
        result = zarr.open_group(str(path), mode='r')
        self.assertEqual(result['features'].shape,(1,3,3,2))
        self.assertTrue(result['valid'][:].all())
        self.assertEqual(result.attrs['origin_yx'],[0,0])
        with self.assertRaisesRegex(ValueError,'already exists'):
            render(mesh,self.volume,path,[0,0],[3,3],4,[0],1,0)
        self.assertTrue(result['valid'][:].all())


if __name__ == '__main__':
    unittest.main()
