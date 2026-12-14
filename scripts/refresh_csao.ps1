param(
    [Parameter(Mandatory)]
    [string]$Orders,
    [Parameter(Mandatory)]
    [string]$Vendors,
    [string]$SnapshotDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) '.csao/serving')
)

$ErrorActionPreference = 'Stop'
$ordersPath = (Resolve-Path -LiteralPath $Orders).Path
$vendorsPath = (Resolve-Path -LiteralPath $Vendors).Path
$modelFolder = $SnapshotDirectory
$snapshot = Join-Path $modelFolder 'model.joblib'
$previous = Join-Path $modelFolder 'previous.joblib'
$validation = Join-Path $modelFolder 'refresh_validation.json'
$marker = Join-Path $modelFolder 'source.sha256'
$digest = "$( (Get-FileHash -LiteralPath $ordersPath).Hash ):$( (Get-FileHash -LiteralPath $vendorsPath).Hash )"

if ((Test-Path -LiteralPath $snapshot) -and (Test-Path -LiteralPath $marker) -and
    ((Get-Content -LiteralPath $marker -Raw).Trim() -eq $digest)) {
    Write-Output 'No changes to the source files.'
    exit 0
}

New-Item -ItemType Directory -Path $modelFolder -Force | Out-Null
$candidate = Join-Path $modelFolder ("candidate-" + [guid]::NewGuid() + ".joblib")
$candidateReport = "$candidate.json"
& (Join-Path (Split-Path -Parent $PSScriptRoot) 'myenv/Scripts/python.exe') -u (Join-Path (Split-Path -Parent $PSScriptRoot) 'src/benchmark_cart.py') `
    --orders $ordersPath --vendors $vendorsPath --output $candidateReport --artifact $candidate --refresh-history
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$metrics = (Get-Content -LiteralPath $candidateReport -Raw | ConvertFrom-Json).metrics
if ($metrics.cart_aware_xgboost.recall_at_10 -lt $metrics.tifu_knn.recall_at_10) {
    throw "Candidate Recall@10 is below the TIFU-KNN baseline. Candidate files retained for review."
}
if (Test-Path -LiteralPath $snapshot) {
    [System.IO.File]::Replace($candidate, $snapshot, $previous)
} else {
    Move-Item -LiteralPath $candidate -Destination $snapshot
}
Move-Item -LiteralPath $candidateReport -Destination $validation -Force
Set-Content -LiteralPath $marker -Value $digest
Write-Output 'Snapshot published. Restart the local service to load it.'
