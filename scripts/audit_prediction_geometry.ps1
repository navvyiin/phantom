$ErrorActionPreference = "Stop"

$root = "D:\phantom_v2"
$dir = Join-Path $root "artifacts\validation\xview3_vv_labelled_crop_inference_20261015\visual_error_analysis"
$inputCsv = Join-Path $dir "prediction_match_audit.csv"

if (-not (Test-Path $inputCsv)) {
    throw "Missing input CSV: $inputCsv"
}

$rows = @(Import-Csv $inputCsv)
if ($rows.Count -eq 0) {
    throw "The prediction audit CSV contains no rows."
}

function Get-Number($row, $name) {
    $value = $row.$name
    if ([string]::IsNullOrWhiteSpace([string]$value)) {
        return $null
    }
    return [double]::Parse(
        [string]$value,
        [Globalization.CultureInfo]::InvariantCulture
    )
}

# Calculate geometry while preserving all original CSV columns.
$boxes = @(
    foreach ($row in $rows) {
        $x1 = Get-Number $row "x1"
        $y1 = Get-Number $row "y1"
        $x2 = Get-Number $row "x2"
        $y2 = Get-Number $row "y2"
        $score = Get-Number $row "score_raw"
        $bestIoU = Get-Number $row "best_reference_iou"

        if ($null -in @($x1, $y1, $x2, $y2, $score)) {
            throw "Missing required geometry or score in prediction $($row.prediction_index)"
        }

        $width = $x2 - $x1
        $height = $y2 - $y1

        if ($width -le 0 -or $height -le 0) {
            throw "Invalid box dimensions in prediction $($row.prediction_index)"
        }

        $area = $width * $height
        $aspect = $width / $height
        $matched01 = -not [string]::IsNullOrWhiteSpace(
            [string]$row.greedy_match_iou_ge_0_1
        )
        $matched05 = -not [string]::IsNullOrWhiteSpace(
            [string]$row.greedy_match_iou_ge_0_5
        )

        $category = if ($matched05) {
            "matched_iou_0.5"
        } elseif ($matched01) {
            "matched_iou_0.1_only"
        } else {
            "unmatched_iou_0.1"
        }

        $copy = [ordered]@{}
        foreach ($property in $row.PSObject.Properties) {
            $copy[$property.Name] = $property.Value
        }

        $copy["width_px"] = [math]::Round($width, 3)
        $copy["height_px"] = [math]::Round($height, 3)
        $copy["area_px2"] = [math]::Round($area, 3)
        $copy["aspect_ratio"] = [math]::Round($aspect, 3)
        $copy["matched_iou_0_1"] = $matched01
        $copy["matched_iou_0_5"] = $matched05
        $copy["geometry_group"] = $category

        [pscustomobject]$copy
    }
)

$geometryPath = Join-Path $dir "prediction_geometry_audit.csv"
$boxes | Export-Csv -Path $geometryPath -NoTypeInformation -Encoding utf8

# Summarize distributions by matching group.
$groups = @(
    foreach ($groupName in @(
        "matched_iou_0.5",
        "matched_iou_0.1_only",
        "unmatched_iou_0.1"
    )) {
        $group = @($boxes | Where-Object { $_.geometry_group -eq $groupName })
        if ($group.Count -eq 0) { continue }

        $scores = @($group | ForEach-Object { [double]$_.score_raw } | Sort-Object)
        $widths = @($group | ForEach-Object { [double]$_.width_px } | Sort-Object)
        $heights = @($group | ForEach-Object { [double]$_.height_px } | Sort-Object)
        $areas = @($group | ForEach-Object { [double]$_.area_px2 } | Sort-Object)
        $aspects = @($group | ForEach-Object { [double]$_.aspect_ratio } | Sort-Object)

        [pscustomobject]@{
            group = $groupName
            count = $group.Count
            score_mean = [math]::Round(($scores | Measure-Object -Average).Average, 5)
            score_median = [math]::Round($scores[[math]::Floor(($scores.Count - 1) / 2)], 5)
            width_median_px = [math]::Round($widths[[math]::Floor(($widths.Count - 1) / 2)], 2)
            height_median_px = [math]::Round($heights[[math]::Floor(($heights.Count - 1) / 2)], 2)
            area_median_px2 = [math]::Round($areas[[math]::Floor(($areas.Count - 1) / 2)], 2)
            aspect_median = [math]::Round($aspects[[math]::Floor(($aspects.Count - 1) / 2)], 3)
            boxes_area_over_2000 = @($group | Where-Object { [double]$_.area_px2 -gt 2000 }).Count
            boxes_area_over_5000 = @($group | Where-Object { [double]$_.area_px2 -gt 5000 }).Count
            boxes_width_over_80 = @($group | Where-Object { [double]$_.width_px -gt 80 }).Count
            boxes_height_over_60 = @($group | Where-Object { [double]$_.height_px -gt 60 }).Count
        }
    }
)

# Find pairs of predictions with substantial mutual box overlap.
# This is a geometric diagnostic, not proof of duplicate detections.
$pairs = [System.Collections.Generic.List[object]]::new()

for ($i = 0; $i -lt $boxes.Count; $i++) {
    $a = $boxes[$i]

    for ($j = $i + 1; $j -lt $boxes.Count; $j++) {
        $b = $boxes[$j]

        $ix1 = [math]::Max([double]$a.x1, [double]$b.x1)
        $iy1 = [math]::Max([double]$a.y1, [double]$b.y1)
        $ix2 = [math]::Min([double]$a.x2, [double]$b.x2)
        $iy2 = [math]::Min([double]$a.y2, [double]$b.y2)

        $iw = [math]::Max(0, $ix2 - $ix1)
        $ih = [math]::Max(0, $iy2 - $iy1)
        $intersection = $iw * $ih

        if ($intersection -le 0) { continue }

        $areaA = [double]$a.width_px * [double]$a.height_px
        $areaB = [double]$b.width_px * [double]$b.height_px
        $union = $areaA + $areaB - $intersection

        if ($union -le 0) { continue }

        $iou = $intersection / $union
        if ($iou -ge 0.5) {
            $pairs.Add([pscustomobject]@{
                prediction_a = $a.prediction_index
                score_a = [double]$a.score_raw
                prediction_b = $b.prediction_index
                score_b = [double]$b.score_raw
                mutual_iou = [math]::Round($iou, 4)
                group_a = $a.geometry_group
                group_b = $b.geometry_group
            })
        }
    }
}

$pairsPath = Join-Path $dir "prediction_overlap_pairs_iou_ge_0_5.csv"
$pairs | Sort-Object mutual_iou -Descending |
    Export-Csv -Path $pairsPath -NoTypeInformation -Encoding utf8

$largeUnmatched = @(
    $boxes |
        Where-Object { $_.geometry_group -eq "unmatched_iou_0.1" } |
        Sort-Object { [double]$_.area_px2 } -Descending |
        Select-Object -First 20
)

$largePath = Join-Path $dir "largest_unmatched_predictions.csv"
$largeUnmatched | Export-Csv -Path $largePath -NoTypeInformation -Encoding utf8

$summary = [ordered]@{
    experiment = "xview3-vv-labelled-crop-diagnostic-20261015"
    input_csv = $inputCsv
    prediction_count = $boxes.Count
    group_summaries = @($groups)
    overlap_pair_count_iou_ge_0_5 = $pairs.Count
    large_unmatched_count = $largeUnmatched.Count
    interpretation_limits = @(
        "Box geometry and overlap do not establish vessel identity.",
        "Unmatched predictions are not automatically false positives.",
        "The crop was selected using annotations and is not an independent evaluation sample.",
        "The detector was trained on HRSID, not Sentinel-1.",
        "Detector scores are uncalibrated."
    )
}

$summaryPath = Join-Path $dir "prediction_geometry_summary.json"
$summary | ConvertTo-Json -Depth 8 |
    Set-Content -Path $summaryPath -Encoding utf8

Write-Host "`n=== GEOMETRY BY MATCHING GROUP ===" -ForegroundColor Cyan
$groups | Format-Table -AutoSize

Write-Host "`n=== TOP 15 LARGEST UNMATCHED BOXES ===" -ForegroundColor Cyan
$largeUnmatched |
    Select-Object prediction_index, score_raw, width_px, height_px,
        area_px2, aspect_ratio, best_reference_iou |
    Format-Table -AutoSize

Write-Host "`n=== HIGH-OVERLAP PREDICTION PAIRS (IoU >= 0.5) ===" -ForegroundColor Cyan
$pairs |
    Sort-Object mutual_iou -Descending |
    Select-Object -First 20 |
    Format-Table -AutoSize

Write-Host "`n=== OUTPUT FILES ===" -ForegroundColor Green
Write-Host $geometryPath
Write-Host $pairsPath
Write-Host $largePath
Write-Host $summaryPath
