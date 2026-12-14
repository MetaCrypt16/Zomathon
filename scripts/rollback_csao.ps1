param(
    [string]$SnapshotDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) '.csao/serving')
)

$ErrorActionPreference = 'Stop'
$folder = (Resolve-Path -LiteralPath $SnapshotDirectory).Path
$snapshot = Join-Path $folder 'model.joblib'
$previous = Join-Path $folder 'previous.joblib'
$backup = Join-Path $folder ("rolled-back-" + [guid]::NewGuid() + ".joblib")
[System.IO.File]::Replace($previous, $snapshot, $backup)
$marker = Join-Path $folder 'source.sha256'
if (Test-Path -LiteralPath $marker) { Clear-Content -LiteralPath $marker }
Write-Output 'Previous snapshot restored. Restart the local service to load it.'
