<#
.SYNOPSIS
    Automated Windows build script to produce the standalone CD_READY package for Pneumora.
.DESCRIPTION
    1. Builds the static Next.js frontend export (frontend/out).
    2. Generates the Windows application icon (packaging/pneumora.ico).
    3. Bundles Pneumora.exe via PyInstaller (--onefile) with TensorFlow, Keras, FastAPI,
       EfficientNetB0 fine-tuned weights, Grad-CAM, and the 5 benchmark test samples.
    4. Copies CD_READY/README.txt and verifies total package size <= 700 MB.
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  PNEUMORA - Automated Standalone Windows (.exe) Build" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Step 1: Build static Next.js frontend
Write-Host "`n[1/4] Building Next.js static frontend export..." -ForegroundColor Yellow
Push-Location "$RepoRoot\frontend"
$env:STATIC_EXPORT = "1"
npm run build
if ($LASTEXITCODE -ne 0) {
    Pop-Location
    throw "Frontend static build failed."
}
Pop-Location

# Step 2: Generate .ico icon
Write-Host "`n[2/4] Generating Windows icon..." -ForegroundColor Yellow
python -c "from PIL import Image; img = Image.open('frontend/public/pneumora-icon.png').convert('RGBA'); img.save('packaging/pneumora.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to generate packaging/pneumora.ico"
}

# Step 3: Run PyInstaller
Write-Host "`n[3/4] Bundling Pneumora.exe with PyInstaller (this may take 2-4 minutes)..." -ForegroundColor Yellow
$env:KERAS_HOME = Join-Path $env:TEMP "pneumora_keras_build"
$env:TF_CPP_MIN_LOG_LEVEL = "2"
if (Test-Path "$RepoRoot\CD_READY\Pneumora.exe") {
    Remove-Item "$RepoRoot\CD_READY\Pneumora.exe" -Force
}
python -m PyInstaller --noconfirm --clean --distpath "$RepoRoot\CD_READY" --workpath "$RepoRoot\packaging\build" "$RepoRoot\packaging\Pneumora.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

# Step 4: Ensure README.txt and Sample_X-Rays are present in CD_READY and verify size
Write-Host "`n[4/4] Verifying CD_READY folder..." -ForegroundColor Yellow
if (Test-Path "$RepoRoot\packaging\CD_README.txt") {
    Copy-Item "$RepoRoot\packaging\CD_README.txt" "$RepoRoot\CD_READY\README.txt" -Force
}

$sampleDest = "$RepoRoot\CD_READY\Sample_X-Rays"
New-Item -ItemType Directory -Path $sampleDest -Force | Out-Null
$normalSample = "$RepoRoot\archive (5)\Pneumonia_Chest_Xray\NORMAL\IM-0003-0001.jpeg"
$pneuSample = "$RepoRoot\archive (5)\Pneumonia_Chest_Xray\PNEUMONIA\person1004_bacteria_2935.jpeg"
if (Test-Path $normalSample) { Copy-Item $normalSample "$sampleDest\NORMAL_Sample.jpeg" -Force }
if (Test-Path $pneuSample) { Copy-Item $pneuSample "$sampleDest\PNEUMONIA_Sample.jpeg" -Force }

$totalBytes = (Get-ChildItem "$RepoRoot\CD_READY" -Recurse -File | Measure-Object -Property Length -Sum).Sum
$totalMB = [math]::Round($totalBytes / 1MB, 2)
Write-Host "`nCD_READY total size: $totalMB MB (700 MB CD limit)" -ForegroundColor Green

if ($totalBytes -le 700MB) {
    Write-Host "SUCCESS: Package fits cleanly on a standard 700 MB CD-R!" -ForegroundColor Green
} else {
    Write-Warning "Package exceeds 700 MB ($totalMB MB). Consider a 4.7 GB DVD or USB drive."
}
