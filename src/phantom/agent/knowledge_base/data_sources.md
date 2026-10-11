# PHANTOM training and full-scene data source notes

- xView3-SAR: https://iuu.xview.us/ and https://github.com/DIUx-xView . Pin release id, label schema, terms and download checksums. Use its large images for full-scene transfer/evaluation where labels allow.
- HRSID: https://github.com/chaozhong2010/HRSID . Useful for initial chip training; verify whether each annotation represents a mask, axis-aligned rectangle or oriented box before conversion.
- SSDD: https://github.com/TianwenZhang0825/SSDD . Pin the exact variant and data split; different derivatives may use different box formats.
- STAC is a metadata/catalog specification, not itself an imagery provider: https://stacspec.org/en/about/stac-spec/ . Configure a provider endpoint and access rights rather than assuming assets are publicly downloadable.

The split unit is the source scene. Derive tile memberships after splitting; overlapping chips must not leak across training, calibration and test partitions. State differences between labelled benchmarks and the real full-scene data.
