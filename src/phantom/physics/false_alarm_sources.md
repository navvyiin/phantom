# SAR false-alarm source catalogue (versioned research note)

This is a classification checklist, not a claim that every bright object has one cause. For each selected candidate, use image chips, contextual layers, geometry and repeat passes to document the evidence and uncertainty.

| Candidate source | Expected clues to inspect | Important caveat |
|---|---|---|
| Wind-driven sea clutter | Bright rough-water patches, wind direction/sea-state context, diffuse rather than stable object response | Strong clutter can obscure a real vessel; environmental metadata may be coarse |
| Ship wake or sidelobe | Linear/curved extensions from a strong return, repeated geometry relative to peak target, PSF context | A wake can be evidence of a real moving vessel, but wake pixels are not an extra vessel |
| Azimuth/range ambiguity | Alignment with known range/azimuth ambiguity geometry and strong-scatterer locations | Verify product acquisition geometry and processing annotations |
| Offshore platform / oil rig | Persistent fixed location across passes and relation to infrastructure layers | A fixed target can still contain vessels nearby |
| Wind farm | Repeated fixed locations/arrays; context layer; stable temporal footprint | Wind-farm blades and supports vary with geometry; do not simply mask without checking |
| Ice / icebergs | Temperature/seasonal context, texture and drift consistency, optical/other SAR comparison if available | Vessel-like shapes can occur; a single intensity chip may not disambiguate |
| Coast/port infrastructure | Shoreline proximity, land-mask/geolocation and persistent structures | Port scenes contain genuine tightly spaced vessels and require careful matching |
| Fishing gear / buoys / small craft | Size, persistence, context, wakes and repeat-pass movement | Weak labels and pixel resolution may make class identity indeterminate |
| Processing artefacts | Tiling seams, no-data edges, thermal noise, scalloping, calibration anomalies, resampling | Check processing history before deleting detections |

For the failure gallery, retain the original calibrated chip, annotation overlay, local clutter patch, model and CFAR score, estimated uncertainty, orbit/acquisition metadata, AIS context and a written physical hypothesis. Separate confirmed explanations from plausible ones.
