Push-Location $PSScriptRoot
try {
    & python -m mgpd_direct demo @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
