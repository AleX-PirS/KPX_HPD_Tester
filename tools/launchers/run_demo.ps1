Push-Location (Join-Path $PSScriptRoot "../..")
try {
    & python -m mgpd_direct demo @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
