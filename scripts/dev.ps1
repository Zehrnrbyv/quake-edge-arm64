# Windows helper: runs any make target inside the cross-compile container.
# Usage:  .\scripts\dev.ps1 run-hello
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Target = @("all"))

$root = Split-Path -Parent $PSScriptRoot
$image = "quake-edge-dev"

docker image inspect $image *> $null
if ($LASTEXITCODE -ne 0) {
    docker build -t $image (Join-Path $root "docker")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

docker run --rm -v "${root}:/work" $image make @Target
exit $LASTEXITCODE
