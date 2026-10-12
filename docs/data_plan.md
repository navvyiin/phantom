# Data acquisition and experiment plan

## Dataset roles

### 1. xView3-SAR: full-scene evaluation and vessel length/characterisation

Use the official xView3-SAR release as the main route to large, Sentinel-1 analysis-ready scenes with vessel and offshore-structure annotations. The published dataset describes nearly 1,000 large images, averaging roughly 29,400 x 24,400 pixels, with ancillary wind-state and bathymetry rasters. That makes it more relevant to PHANTOM's full-scene goals than relying entirely on small chips.

Official starting points:

- Data and challenge information: https://iuu.xview.us/
- Code organisation: https://github.com/DIUx-xView
- Dataset paper: https://arxiv.org/abs/2206.00897

Inspect the current terms, version, annotation schema, available splits and checksum files before downloading. Save the exact source release and licence/terms in the experiment manifest.

### 2. HRSID: chip-level detector training and an initial OBB path

HRSID provides 5,604 cropped high-resolution SAR images and 16,951 ship instances, with COCO-style annotations. It includes different sea conditions, polarisation and coastal-port content. Use it to establish a reproducible chip-level baseline and to investigate whether axis-aligned boxes can be converted safely or whether a native oriented annotation subset is required.

Official repository: https://github.com/chaozhong2010/HRSID

Do not assume HRSID's imagery and xView3 scenes have identical resolution, radiometry, target definitions or annotation policies. Treat transfer between them as an experiment, not a guaranteed improvement.

### HRSID provisional grouped validation protocol

The current JPG release is stored at
`data/raw/hrsid_jpg/HRSID_JPG`. Its separate COCO annotation files are
`annotations/train2017.json` and `annotations/test2017.json`. The combined
`train_test2017.json` is retained for audit/comparison and is not silently
substituted for the separate files.

A provisional development split has been generated and independently
validated at:

`artifacts/validation/hrsid_provisional_grouped_split_seed2026.json`

Manifest SHA-256:
`88de42f07082cecca0b893f392e69949eef7fe5382d4c093219874f750e082a9`

The split uses seed 2026 and filename prefixes matching `^(P\d+)_` as
provisional grouping keys. It assigns 109 groups / 2,805 images / 8,552
annotations to training and 28 groups / 837 images / 2,495 annotations to
validation. The official test split remains unchanged at 1,962 images and
5,922 annotations.

The manifest validation passed: it covers all 3,642 official training
images exactly once, all referenced images exist, the training and
validation prefixes do not overlap, and there is no exact filename overlap
with the official test set.

**Critical limitation:** filename prefixes have not been independently
verified as original source-scene identifiers. All 136 prefixes in the
official test set also occur in the official training set. Therefore this
provisional split supports reproducible internal development only; it does
not establish leakage-free evaluation on independently verified source
scenes. Do not claim source-scene independence from this split.

The source annotation JSON SHA-256 values are recorded in the manifest:
- `train2017.json`: `b475bd3842b1a26f8f41a90d54406b633a0a8dce0afb2feb5b5a7ea3d77030b0`
- `test2017.json`: `ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e`
- `train_test2017.json`: `b4805aa29c3a54e580df67687106ccb0e3a181b750fc9fdc830a656037803645`

A semantic comparison found 26 images whose annotations differ between
the separate train/test files and the combined file: 22 annotations are
missing from the combined file and 4 are added in it. This discrepancy is
unresolved. Do not silently reconcile or repair labels; retain the audit
reports under `artifacts/validation` and document the annotation source used
for every experiment.

The manifest and structural checks do not validate detector accuracy,
annotation correctness, licensing, or source-scene independence. Training
and detector evaluation remain pending.

### 3. SSDD: optional comparison dataset

SSDD is a widely used SAR ship-detection benchmark with axis-aligned and rotated-box variants available through community/official project materials. Add it only after the first end-to-end pipeline works, and record the precise release and provenance. It is useful for comparison, but its sensor and scene distribution should not be conflated with a Sentinel-1-only full-scene test.

A useful project reference is the SAR dataset repository and associated release information at https://github.com/karthik-bommineni/SAR-Dataset. Verify provenance and original terms before use.

## Minimum three-scene experiment

Choose three **labelled, full-scene** acquisitions from different conditions, rather than simply choosing three attractive images:

1. Relatively homogeneous offshore water as a baseline clutter condition.
2. Coastal or port-adjacent waters with strong land/structure interference.
3. A more difficult offshore condition with elevated wind-driven clutter, structures, wakes or dense traffic, as supported by metadata and imagery.

For each scene record the product ID, acquisition start/end, orbit direction, mode, polarisation, pixel spacing, incidence-angle range, area in km², wind/sea-state ancillary source if available, label count and provenance. Do not infer sea state from image appearance alone if a quantitative sea-state label is needed for an ablation.

## Splitting rules

- Keep full source scenes separate across train, validation and test. Never create overlapping tiles first and then random-split those tiles.
- Reserve a scene-level calibration split for confidence calibration and conformal estimation. Do not tune the model on the calibration scenes after selecting its calibration quantile.
- Keep a final untouched scene-level test split for report numbers.
- If the available xView3 benchmark partition already prescribes splits, retain those for comparability. Any additional locally defined split must be documented.
- Use a fixed random seed and export tile-to-scene mapping files.

## Raster handling

1. Preserve source products and metadata unchanged in external storage.
2. Make calibrated linear-intensity arrays for algorithms that require power values. Store log-scaled versions only as derived visualisation/model inputs with their transform recorded.
3. Use a geospatially correct raster window/tiling procedure with known affine transform and CRS. Save the pixel-to-ground transform for each tile.
4. Generate incidence-angle, valid-data and optional auxiliary channels with consistent tiling. Avoid using a displayed PNG screenshot as a measurement raster.
5. Write each prediction in tile coordinates first, map it to scene coordinates, merge overlaps using rotated-box-aware deduplication, then export scene-level GeoJSON/GeoParquet.
6. Test full-scene outputs against original annotations after geospatial transformation. Check for duplicated detections at tile seams and partial coverage at boundaries.

## AIS evidence

AIS data access, completeness and licensing depend on provider, location and historical time window. Start with a deterministic synthetic-injection dataset so the fusion algorithm can be tested with known AIS-on/off status and controlled position/time uncertainty. Then add real AIS observations only when their timestamps, coordinate reference, message type and coverage assumptions can be documented. Do not claim a real-scene dark-vessel rate when AIS coverage is not characterised.

## Data manifest template

Every run should store:

```yaml
run_id: "unique-run-id"
source_dataset: "xView3-SAR"
source_version: "exact release/version"
scene_ids: ["scene-a", "scene-b", "scene-c"]
scene_split_manifest_sha256: "..."
calibration_version: "processor-and-lut-version"
model_commit: "git commit SHA"
config_sha256: "..."
random_seed: 42
label_policy: "documented annotation interpretation"
notes: "..."
```
