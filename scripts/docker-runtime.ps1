[CmdletBinding()]
param([ValidateSet('auto','slim','classic')][string] $Mode = $(if ($env:PYEIDORS_RUNTIME) { $env:PYEIDORS_RUNTIME } else { 'auto' }))
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$settings = ConvertFrom-StringData -StringData (Get-Content -LiteralPath (Join-Path $root 'docker\runtime.env') -Raw -Encoding UTF8)
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker CLI was not found. Use the Windows portable app or install Docker Desktop.'
}
$os = & docker info --format '{{.OSType}}'
if ($LASTEXITCODE -ne 0 -or $os -ne 'linux') {
    throw 'Start Docker Desktop in Linux containers mode and try again.'
}
function Test-LocalRuntimeImage([string] $Name) {
    $ErrorActionPreference = 'Continue'
    & docker image inspect $Name 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}
$archive = Join-Path (Join-Path $root 'runtime') $settings.OFFLINE_ARCHIVE
$slim = $settings.SLIM_IMAGE
$classic = $settings.CLASSIC_IMAGE
if ($Mode -eq 'classic') {
    if (-not (Test-LocalRuntimeImage $classic)) {
        & docker pull --platform linux/amd64 $classic | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'Unable to fetch the classic image.' }
    }
    return $classic
}
if (Test-LocalRuntimeImage $slim) { return $slim }
if (Test-Path -LiteralPath $archive -PathType Leaf) {
    Write-Host 'Loading the bundled CPU image...'
    & docker load --input $archive | Out-Host
} elseif ($Mode -eq 'auto' -and (Test-LocalRuntimeImage $classic)) {
    return $classic
} else {
    Write-Host 'Building the small CPU environment from pinned Python wheels...'
    & docker build --platform linux/amd64 --tag $slim --file (Join-Path $root 'docker\Dockerfile.eithost') $root | Out-Host
}
if ($LASTEXITCODE -ne 0 -or -not (Test-LocalRuntimeImage $slim)) {
    throw 'CPU image setup failed. Check Docker and the selected offline archive.'
}
return $slim
