param([Parameter(Mandatory=$true)][string]$ProjectRoot)
$ErrorActionPreference = 'Stop'
$work = Join-Path $ProjectRoot 'work'
$run = Join-Path $work 'rd-next'
$lab = Join-Path $work 'team97'
$output = Join-Path $ProjectRoot 'outputs/RD-next'
$forward = Join-Path $output 'forward'
$python = Join-Path $work 'clean/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $run
$env:TMP = $run
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (Test-Path "$forward/comparison.csv") {
        Write-Output 'COMPLETE'
        return
    }
    & $python -m rdnext.refresh "$run/fresh"
    if ($LASTEXITCODE) {throw 'Student archive refresh failed'}
    & $python -m rdnext.forward "$run/fresh" $lab "$work/adaptive-1m/artifacts/adaptive-model.json" $forward
    if ($LASTEXITCODE) {throw 'Forward run failed'}
    $status = Get-Content "$forward/status.json" -Raw | ConvertFrom-Json
    Write-Output $status
    if ($status.state -eq 'COMPLETE') {
        $day = $status.test
        & "$run/env/Scripts/python.exe" -m rdnext.stack "$run/dec20" "$forward/$day.npz" "$forward/$day-stack.npz"
        if ($LASTEXITCODE) {throw 'Stack evaluation failed'}
        & $python -m rdnext.future_compare $lab $forward "$ProjectRoot/outputs/Team97/locked.json"
        if ($LASTEXITCODE) {throw 'Comparison failed'}
    }
} finally {
    Pop-Location
}
