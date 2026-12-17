# Rebuild every result in docs/evaluation.md from the MOT17 training data.
#
# Run from the repository root after installing the package:
#     .\scripts\reproduce.ps1
#     .\scripts\reproduce.ps1 -Device cpu (slower, and timings will differ()
#
# Expects MOT17 extracted under data\raw\mot17\MOT17\train (see data\README.md).
# Writes everything to results\, which Git ignores.

param(
    [string]$Device = '0',
    [string]$Python = '.\.venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
$train = 'data\raw\mot17\MOT17\train'
$all = '09', '02', '04', '05', '10', '11', '13'
$heldOut = '02', '04', '05', '10', '11', '13'

function Invoke-Step {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: python $($Arguments -join ' ')" }
}

# 1. Audit: ground-truth summary and overlays for all seven sequences
foreach ($id in $all) {
    Invoke-Step '-m', 'assetiq.mot', '--sequence', "$train\MOT17-$id-FRCNN"
}

# 2. Detection at the reference setting (640) for all seven sequences
foreach ($id in $all) {
    Invoke-Step '-m', 'assetiq.detection', '--sequence', "$train\MOT17-$id-FRCNN", '--imgsz', '640', '--device', $Device
}

# 3. Optimization sweep on the development sequence only (D012)
$dev = "$train\MOT17-09-FRCNN"
$devDetections = 'results\mot17\MOT17-09\detections'
foreach ($size in '320', '960', '1280') {
    Invoke-Step '-m', 'assetiq.detection', '--sequence', $dev, '--imgsz', $size, '--device', $Device
}
Invoke-Step '-m', 'assetiq.detection', '--sequence', $dev, '--imgsz', '640', '--half', '--device', $Device

foreach ($run in 'yolo11n_320_fp32', 'yolo11n_640_fp32', 'yolo11n_960_fp32', 'yolo11n_1280_fp32', 'yolo11n_640_fp16') {
    Invoke-Step '-m', 'assetiq.tracking', '--sequence', $dev, '--detection-run', "$devDetections\$run", '--device', $Device
}
foreach ($run in 'yolo11n_640_fp32', 'yolo11n_960_fp32') {
    Invoke-Step '-m', 'assetiq.tracking', '--sequence', $dev, '--detection-run', "$devDetections\$run", '--stride', '2', '--device', $Device
}
Invoke-Step '-m', 'assetiq.evaluation', '--sequence', $dev

# 4. Frozen setting on the six held-out sequences, run once (D006, D012)
foreach ($id in $heldOut) {
    $sequence = "$train\MOT17-$id-FRCNN"
    Invoke-Step '-m', 'assetiq.detection', '--sequence', $sequence, '--imgsz', '960', '--device', $Device
    Invoke-Step '-m', 'assetiq.tracking', '--sequence', $sequence, '--detection-run', "results\mot17\MOT17-$id\detections\yolo11n_960_fp32", '--stride', '2', '--device', $Device
    Invoke-Step '-m', 'assetiq.evaluation', '--sequence', $sequence
}
Invoke-Step '-m', 'assetiq.summary', '--config', 'yolo11n_960_fp32_s2'

# 5. Sample videos
$runs09 = 'results\mot17\MOT17-09\tracks\yolo11n_960_fp32_s2'
$runs11 = 'results\mot17\MOT17-11\tracks\yolo11n_960_fp32_s2'
Invoke-Step '-m', 'assetiq.visualization', '--sequence', $dev, '--track-run', "$runs09\iou", "$runs09\sort"
Invoke-Step '-m', 'assetiq.visualization', '--sequence', "$train\MOT17-11-FRCNN", '--track-run', "$runs11\sort", "$runs11\bytetrack"

Write-Host 'Done. Open notebooks\01_mot17_tracking_walkthrough.ipynb to see the results.'