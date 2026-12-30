# Sheet reseat: keep GrowPatch patches on one sheet

`vc_grow_seg_from_seed` (GrowPatch) often moves onto a neighbouring sheet while it grows. This tool finds where that happens with the
[winding-surface model v3](https://huggingface.co/scrollprize/winding_surface_model) and moves the patch back to the sheet it was started on.

Input: tifxyz patches, a CT volume (uint8 zarr v2, about 8-9.5 µm), the model checkpoint. Output: tifxyz patches on the same grid, readable by the VC3D tools.

![A patch before and after](img/flat_example_PHerc0814_seed1.png)

*PHerc0814, one patch. Left: CT on the traced surface, a patchwork of several layers. Middle: winding offset from the seed's sheet. Right: the same patch moved back; fibres run through.*

## Result

Five scrolls, 64 seeds each, always the first ~2,100 slices of the top third of the scan, which v3 was not trained on. Ground truth:
[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k). Traced with the VC3D release of 2026-12-21 (adbc99a), step 20, 200 generations, on the m7 surface prediction.

| scroll | wrong sheet, traced | wrong sheet, **reseated** | ground truth covered, traced | covered, **reseated** |
|---|---|---|---|---|
| PHerc0125 | 36.7 % [26.6, 47.1] | **2.2 %** [1.4, 3.1] | 48.9 % | **86.8 %** |
| PHerc0800 | 37.3 % [29.2, 45.4] | **2.1 %** [1.2, 3.4] | 49.3 % | **84.3 %** |
| PHerc0814 | 24.8 % [18.3, 32.7] | **3.4 %** [2.5, 4.5] | 57.0 % | **82.1 %** |
| PHerc1203 | 35.1 % [26.9, 44.7] | **4.5 %** [1.4, 8.9] | 52.1 % | **88.1 %** |
| PHerc1447 | 29.3 % [19.3, 39.2] | **1.8 %** [0.8, 3.7] | 59.8 % | **91.9 %** |

*Wrong sheet*: share of the seed's ground-truth sheet where the surface is 5-40 voxels away along the normal, out of those where it is within 3 voxels or on a neighbour.
*Covered*: share where it is within 3 voxels. Brackets: 95 % bootstrap over patches.

### Against other ways to get clean patches

Only patches that start on the right sheet, share on the wrong sheet:

| scroll | GrowPatch | Sheet Lock (#2900) | kept where 4 reruns agree | this tool, cut only (tol 0.2) |
|---|---|---|---|---|
| PHerc0125 | 15.9 % | 19.7 % | 15.8 % | 3.7 % (88 % of the right sheet kept) |
| PHerc0800 | 28.7 % | 29.7 % | 19.6 % | 4.8 % (90 % of the right sheet kept) |
| PHerc0814 | 21.5 % | 20.9 % | 18.4 % | 6.3 % (89 % of the right sheet kept) |
| PHerc1203 | 21.1 % | 22.6 % | 17.2 % | 5.6 % (90 % of the right sheet kept) |
| PHerc1447 | 12.4 % | 14.0 % | 11.4 % | 2.1 % (93 % of the right sheet kept) |

Sheet Lock was run with its defaults (CT gap check off) and stopped at 30 generations, because it otherwise kept growing past 20 cm² and hit a 30 minute limit.

### Against the surfaces the model exports itself

`infer_volume` writes one surface per winding and 192³ cube. In the cube around each seed (wrong sheet / covered):

| scroll | GrowPatch | v3 cube surface | **reseated** | area of one reseated patch, in cube surfaces |
|---|---|---|---|---|
| PHerc0125 | 34.0 % / 53.9 % | 0.7 % / 98.1 % | 0.8 % / 94.5 % | 30 |
| PHerc0800 | 30.3 % / 54.8 % | 1.2 % / 97.0 % | 2.0 % / 86.0 % | 18 |
| PHerc0814 | 20.4 % / 63.4 % | 3.4 % / 94.0 % | 1.2 % / 91.7 % | 11 |
| PHerc1203 | 30.3 % / 56.9 % | 2.7 % / 96.1 % | 3.6 % / 91.5 % | 17 |
| PHerc1447 | 26.3 % / 61.8 % | 2.4 % / 96.8 % | 0.8 % / 93.9 % | 26 |

Inside one cube the exported surface is about as accurate and covers a little more. The reseated patch is one connected surface 11 to 30 times as large.

### Cross-sections

![Cross-sections](img/sections.png)

*One patch per scroll, chosen by rule: most wrong nodes among the patches that start on the right sheet. Last row: the worst result of all 318 patches.*

Flattened views of the same five patches: [PHerc0125](img/flat_PHerc0125_z14016.png), [PHerc0800](img/flat_PHerc0800_z16320.png), [PHerc0814](img/flat_PHerc0814_z13056.png),
[PHerc1203](img/flat_PHerc1203_z12864.png), [PHerc1447](img/flat_PHerc1447_z16384.png). All numbers: [results.json](results.json).

## Use

```
pip install -r requirements.txt        # plus the `vesuvius` package from ScrollPrize/villa, for the model code
python sheet_split.py --patches PATCHES --ct https://.../volume.zarr/0 --ckpt winding_surface_model_v3.pt --out OUT
```

`--origin X Y Z` places patches that were traced in a crop of the volume. CT chunks are downloaded once into `--cache`.
Needs about 6 GB of GPU memory; 64 patches took 7 to 12 minutes on an RTX 5080 with the CT already downloaded.

| output | content |
|---|---|
| `OUT/<name>/<name>_reseated/` | the patch, moved back to the seed's sheet |
| `OUT/<name>/<name>_w+1_0/`, ... | the unchanged patch cut into pieces on one winding each, with the winding offset in `meta.json` |
| `OUT/<name>/winding_offset.tif` | winding offset of every vertex |
| `OUT/pieces.json` | offset and area of every piece |

## How it works

1. v3 runs on the 192³ cubes along the patch. Its phase rises by one per winding and is an integer on every recto.
2. Phase differences between grid neighbours are averaged over the cubes and integrated over the grid (iteratively reweighted least squares). The result is the winding offset of each vertex from the seed.
3. The seed sets offset 0, not the nearest vertex: up to 14 of 64 patches already start on another sheet.
   A seed more than two grid steps away from the patch, as in a patch cropped out of a longer trace, is ignored; the most common phase becomes offset 0.
4. In every cube the seed's sheet is the integer closest to *phase - offset*. Each vertex moves along the smoothed normal to that level, at most 40 voxels. Vertices that disagree with their surroundings or still sit on a step are dropped.

## Limits

- Area is lost where a patch crosses many windings: 50 to 88 % of the vertices remain, depending on the scroll.
- Ground truth exists only around the seeds (up to about 360 voxels). Further out there is only the pair test: two points of one ground-truth sheet, 200-400 voxels apart, lie on different sheets in 3.7 to 11.0 % of the cases before and 0.5 to 4.5 % after.
- A seed half-way between two sheets is ambiguous. That caused the worst result (last row of the figure); the tool now prints a warning for such seeds.
- Four of 318 patches end up with more than 30 % of the seed's ground truth on a wrong sheet.
- Tested at 8.6 and 9.4 µm only. The spiral fit has not been run on the output.

## Related tools

[sheetclean](https://github.com/robwilliams74/sheetclean) flags likely switches from the surface normals and crops the clean regions. [sheet-guard](https://github.com/archie-fox/sheet-guard) repairs surfaces from the CT
without a model. [vesuvius-surface-patches](https://github.com/udemex10/vesuvius-surface-patches) corrects drift of up to 8 voxels on the sheet a mesh follows. None of them was run here.

## Reproduce

`eval/prep_region.py` picks the region and fetches the mask, `eval/make_seeds.py` the seeds and ground truth, `eval/grow.sh` runs GrowPatch, `eval/evaluate.py` and `eval/compare_model.py`
compute the tables, `eval/section.py` and `eval/render.py` draw the figures. Set `ROOT` to the working folder. For PHerc0814 and PHerc1447 the mask is the
[m7 rerun by Yupeng Tang](https://dl.ash2txt.org/community-uploads/yupeng/), for the others the hosted m7 prediction.

Code: MIT. Model: Vesuvius Challenge. Ground truth: ATLAS-15k by Samir Lerognon (MIT). The code was written with an AI assistant.
