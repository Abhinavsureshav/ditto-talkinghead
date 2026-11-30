param(
    [string]$BackendUrl = "",
    [int]$Port = 8080
)

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ClientDir = Join-Path $RepoRoot "app\client"

$TargetUrl = "http://127.0.0.1:$Port/"
if ($BackendUrl) {
    $Encoded = [System.Uri]::EscapeDataString($BackendUrl.Trim())
    $TargetUrl = "http://127.0.0.1:$Port/?backend=$Encoded"
}

Write-Host "Starting Ditto Local UI on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
Write-Host "Open in browser: $TargetUrl" -ForegroundColor Green
Start-Process $TargetUrl
& $Python -m http.server $Port --bind 127.0.0.1 --directory $ClientDir
