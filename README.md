# Scroll Feature Renderer

Project precomputed 3D DINOVOL embeddings onto a registered papyrus mesh from a CPU. The renderer reads the quantized vectors and their scales from local or HTTPS Zarr v2 and writes an aligned Zarr of feature vectors, a validity mask and interpolation coverage. It reads the chunks needed by each output tile, so a full scroll embedding volume is unnecessary.

The output can feed ink and material classification on an existing flattened mesh. Multiple offset planes also let a reviewer compare how the features change as the sampling plane moves through a sheet. Embeddings and masks retain the same UV layout, so users can join them with an existing CT render or supervision without exporting each channel separately. This tool does not classify ink or read text.

The upstream [multichannel rendering issue](https://github.com/ScrollPrize/villa/issues/2968) documents where the existing `render_surface` path rejects `z,y,x,c` inputs. This is a standalone CPU rendering path for already-computed quantized embeddings. The upstream embedding model and renderer have separate code and maintainers.

## Use

Install the dependencies using Python 3.12 and download a tifxyz mesh registered to the source CT volume. The example uses the [public PHerc. 841 embeddings](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings) and the [published w00 surface](https://scrollprize.org/data_browser/PHerc0841).

```sh
python -m pip install -r requirements.txt
python render_features.py \
  https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/resolve/PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr \
  w00.tifxyz projected.zarr --cache ./cache-841 --feature ink \
  --volume-id 20250821151531 --voxel-um 9.366 \
  --origin 2006 2286 --shape 48 48 --step 4 --offsets-um -37.464 0 37.464
```

`--origin` and `--step` are in the flattened mesh’s UV units. The origin is `(row, column)`, and `--shape` is the output sample count on each axis. For a mesh registered at a nonzero pyramid level, `--mesh-level` converts its 3D coordinates to level 0 with an integer power-of-two scale. The output stores the source CT reference, the feature lattice origin and stride, and the UV layout. The sign of a depth offset follows the ordered mesh tangents. It does not identify the recto.

Each feature vector is multiplied by its matching scale before interpolation and normalized after interpolation. The lattice uses the stored origin and the center of each declared voxel block. Invalid mesh nodes, padding and missing Zarr chunks cannot supply a supervised feature. The `coverage` array reports the available interpolation weight, and `valid` marks samples with full support and a nonzero vector. Failed transfers and mismatched vector/scale pairs abort the candidate. A result becomes visible at the output path only after all tiles finish.

## Verify

```sh
python -m unittest -v test_render_features
python verify_real.py ./verify w00 grown-a grown-b w035
```

The second command retrieves the registered meshes and needed feature chunks for four real regions. `verify_real.py` checks the output against independent dense reads with standard Zarr and per-channel trilinear interpolation with SciPy. It records source URLs, input hashes, crop coordinates, depths, validity and the largest absolute component difference. The verification uses two source volumes and all three released feature heads. The 139 example uses the stored nonzero Z origin of its partial slab. The synthetic tests additionally cover invalid geometry, partial coverage, a failed vector/scale pair and output preservation.

| Data window | Head | Valid vectors across three planes | Maximum difference from SciPy |
| --- | --- | ---: | ---: |
| PHerc. 841 w00 | Ink, 32 channels | 6,912 | 8.94 × 10⁻⁸ |
| PHerc. 841 auto-grown 20260220144552896 | Dense, 64 channels | 6,912 | 8.94 × 10⁻⁸ |
| PHerc. 841 auto-grown 20260220174252405 | Tokens, 480 channels | 6,912 | 1.19 × 10⁻⁷ |
| PHerc. 139 w035 | Ink, 32 channels | 3,072 | 1.19 × 10⁻⁷ |

[Verification record](evidence-w00-grown-a-grown-b-w035.json)

The source files and aggregate measurements are in this repository. The tests download third-party data from its original location. No scan, derived render, projection, model weights or transcription is included. Credit the Vesuvius Challenge for the scan and meshes, the DINOVOL team for its model, and Chase Hendrick for the public quantized embedding release. Original datasets retain their published terms. OpenAI Codex assisted with implementation and testing.
