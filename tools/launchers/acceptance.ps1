param([string]$Work = '.\acceptance')
$WorkPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Work)
Push-Location (Join-Path $PSScriptRoot "../..")
try {
    python -X utf8 -m mgpd_direct wizard --work $WorkPath
    $ResultCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $ResultCode
