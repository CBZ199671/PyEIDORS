[CmdletBinding()]
param(
    [ValidateSet('Auto','Portable','Docker')] [string] $Runtime = 'Auto',
    [switch] $Paper,
    [switch] $NoReference,
    [switch] $ArchiveKriging,
    [switch] $Open,
    [ValidateSet('lower','upper')] [string] $Plane,
    [string] $ArchiveData,
    [string] $OutputDirectory,
    [int] $Block,
    [string] $Single,
    [string] $Lower,
    [string] $Upper,
    [ValidateRange(2,9)] [int] $Layers = 5,
    [ValidateSet(3,8)] [int] $Neighbors = 3,
    [double] $Height = 2.0,
    [double] $AxialRangeFactor = 1.0
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).ProviderPath
$python = Join-Path $root 'runtime\win64\python.exe'
if ($Runtime -eq 'Auto') {
    $Runtime = if (Test-Path -LiteralPath $python -PathType Leaf) { 'Portable' } else { 'Docker' }
}
if (-not $OutputDirectory) {
    $sub = if ($Paper) { 'paper-1.5' } else { 'eithost-1.5' }
    if ($ArchiveKriging) { $sub += '-archive' }
    if ($Plane) { $sub += '-' + $Plane }
    if ($PSBoundParameters.ContainsKey('Block')) { $sub += '-' + $Block }
    $OutputDirectory = Join-Path $root ('results\' + $sub)
}
$out = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$culture = [Globalization.CultureInfo]::InvariantCulture
if ($ArchiveKriging -and -not $PSBoundParameters.ContainsKey('Neighbors')) { $Neighbors = 8 }
$solver = @(
    '--layers', $Layers.ToString(), '--neighbors', $Neighbors.ToString(),
    '--height', $Height.ToString('R', $culture), '--axial-range-factor', $AxialRangeFactor.ToString('R', $culture)
)
if ($Paper) { $solver += '--paper' }
if ($ArchiveKriging) { $solver += '--archive-kriging' }
if ($NoReference) { $solver += '--no-reference' }
if ($Plane) { $solver += @('--plane', $Plane.ToLowerInvariant()) }
if ($ArchiveData) { $archive = (Resolve-Path -LiteralPath $ArchiveData).ProviderPath }
foreach ($key in 'Block', 'Single', 'Lower', 'Upper') {
    if ($PSBoundParameters.ContainsKey($key)) {
        $solver += @(("--" + $key.ToLowerInvariant()), ([string]$PSBoundParameters[$key]))
    }
}

if ($Runtime -eq 'Portable') {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'This is a source package. Use Docker or extract the complete Windows x64 package.'
    }
    if ($ArchiveData) { $solver += @('--archive', $archive) }
    $previous = @{}
    try {
        foreach ($key in 'OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYEIDORS_RUNTIME_LABEL') {
            $previous[$key] = [Environment]::GetEnvironmentVariable($key)
            [Environment]::SetEnvironmentVariable($key, '1')
        }
        $env:PYEIDORS_RUNTIME_LABEL = 'windows-x64-portable'
        Write-Output 'PyEIDORS runtime: Windows x64 CPU'
        & $python -B -X utf8 -u (Join-Path $PSScriptRoot 'reproduce.py') --output $out @solver
    } finally {
        foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
    }
} else {
    $image = & (Join-Path $root 'scripts\docker-runtime.ps1')
    Write-Output "PyEIDORS runtime: $image"
    $dockerArgs = @(
        'run', '--rm', '--pull=never', '--platform', 'linux/amd64', '--network', 'none', '--workdir', '/tmp',
        '--volume', ((Join-Path $root 'src') + ':/pyeidors/src:ro'),
        '--volume', ((Join-Path $root 'eit_meshes') + ':/pyeidors/eit_meshes:ro'),
        '--volume', ($PSScriptRoot + ':/pyeidors/examples/eithost:ro'),
        '--volume', ($out + ':/out'),
        '--env', "PYEIDORS_RUNTIME_LABEL=$image",
        '--env', 'PYTHONPATH=/pyeidors/src', '--env', 'PYTHONDONTWRITEBYTECODE=1',
        '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'OMP_NUM_THREADS=1', '--env', 'MKL_NUM_THREADS=1'
    )
    if ($ArchiveData) {
        $dockerArgs += @('--volume', ($archive + ':/archive:ro'))
        $solver += @('--archive', '/archive')
    }
    & docker @dockerArgs $image /opt/final_venv/bin/python -u /pyeidors/examples/eithost/reproduce.py --output /out @solver
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$web = Join-Path $out 'index.html'
Write-Output "Open $web"
if ($Open) { Invoke-Item -LiteralPath $web }
