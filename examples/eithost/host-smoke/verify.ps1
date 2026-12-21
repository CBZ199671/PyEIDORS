[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $EitHostRoot,
    [Parameter(Mandatory)] [string] $Repository,
    [string] $Distro = 'Ubuntu-22.04',
    [string] $Profile = 'docker-pyeidors-1.5'
)
$ErrorActionPreference = 'Stop'
$hostRoot = (Resolve-Path -LiteralPath $EitHostRoot).ProviderPath
$project = Join-Path $PSScriptRoot 'EitSmoke.csproj'
$artifacts = Join-Path ([IO.Path]::GetTempPath()) ('PyEIDORS-smoke-' + [guid]::NewGuid().ToString('N'))
& dotnet build $project "--property:EitHostRoot=$hostRoot" --artifacts-path $artifacts -v:q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& dotnet (Join-Path $artifacts 'bin\EitSmoke\debug\EitSmoke.dll') $Distro $Repository $Profile
exit $LASTEXITCODE
