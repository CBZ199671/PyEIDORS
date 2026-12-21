[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceZip,
    [string]$ImageArchive,
    [string]$ManualPdf,
    [string]$EnglishManualPdf,
    [string]$Packages,
    [string]$BuildRoot = (Join-Path (Get-Location) 'build'),
    [string]$OutputDirectory = (Join-Path (Get-Location) 'dist'),
    [switch]$AlsoCpuOnly,
    [switch]$StageOnly
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
function New-PyEidorsArchive([string]$Label) {
    $null = New-Item -Path $OutputDirectory -ItemType Directory -Force
    $zip = Join-Path $OutputDirectory ("PyEIDORS-1.5.0-$Label.zip")
    if (Test-Path -LiteralPath $zip) { throw "Choose an empty output directory. File already exists: $zip" }
    [System.IO.Compression.ZipFile]::CreateFromDirectory($root, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $true)
    $archive = Get-Item -LiteralPath $zip
    Write-Output "ZIP=$($archive.FullName) ($($archive.Length) bytes)"
}
$python = & uv python find --system --python-preference only-managed 3.11.14
if ($LASTEXITCODE -ne 0 -or -not $python) { throw 'Build requires uv-managed CPython 3.11.14 for Windows x64.' }
$stage = Join-Path $BuildRoot ('stage-' + [guid]::NewGuid().ToString('N').Substring(0,8))
$null = [IO.Directory]::CreateDirectory($stage)
$source = (Resolve-Path -LiteralPath $SourceZip).ProviderPath
[IO.Compression.ZipFile]::ExtractToDirectory($source,$stage)
$root = (Resolve-Path -LiteralPath (Join-Path $stage 'PyEIDORS-1.5')).ProviderPath
if ($EnglishManualPdf) {
    if ([IO.Path]::GetExtension($EnglishManualPdf) -ne '.pdf') { throw 'Expected a printable English PDF manual.' }
    Copy-Item -LiteralPath $EnglishManualPdf -Destination (Join-Path $root 'docs\PyEIDORS-1.5-Manual-en.pdf')
}
if ($ManualPdf) {
    if ([IO.Path]::GetExtension($ManualPdf) -ne '.pdf') { throw 'Expected a printable PDF manual.' }
    Copy-Item -LiteralPath $ManualPdf -Destination (Join-Path $root 'docs\PyEIDORS-1.5-Manual-zh.pdf')
}
if (-not $Packages) {
    $Packages = Join-Path $stage 'wheels'
    & uv pip install --no-python-downloads --python $python --target $Packages --only-binary :all: --link-mode copy -r (Join-Path $root 'requirements-eithost.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the three pinned Windows wheels.' }
}
& $python -I -B (Join-Path $PSScriptRoot 'assemble.py') $root $Packages
if ($LASTEXITCODE -ne 0) { throw 'Portable Python assembly failed.' }
& (Join-Path $PSScriptRoot 'compile.ps1') -Output (Join-Path $root 'PyEIDORS.exe')
& (Join-Path $root 'runtime\win64\python.exe') -B -m pyeidors.eithost doctor --profile cpu-paper
if ($LASTEXITCODE -ne 0) { throw 'Embedded CPU runtime failed the zero-input check.' }
Write-Output "STAGE=$root"
if (-not $StageOnly -and ($AlsoCpuOnly -or -not $ImageArchive)) {
    New-PyEidorsArchive 'Windows-x64-CPU'
}
if ($ImageArchive) {
    $conf = ConvertFrom-StringData -StringData (Get-Content -LiteralPath (Join-Path $root 'docker\runtime.env') -Raw)
    Copy-Item -LiteralPath $ImageArchive -Destination (Join-Path (Join-Path $root 'runtime') $conf.OFFLINE_ARCHIVE)
    if (-not $StageOnly) { New-PyEidorsArchive 'Windows-x64' }
}
