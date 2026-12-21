[CmdletBinding()]
param(
    [string]$Distro,
    [string]$ConfigDirectory = (Join-Path $env:LOCALAPPDATA 'PyEIDORS\1.5\connection'),
    [string]$Repository
)
# Explicitly invoked by the user. No distribution installation, elevation, user
# profile edits, or writes to an existing EitHost installation are performed.
$ErrorActionPreference='Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$profileName = 'docker-pyeidors-1.5'
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw 'Windows Subsystem for Linux (wsl.exe) is required to connect EitHost.'
}
Write-Output '[1/4] WSL2'
$env:WSL_UTF8 = '1'
$installed = @(& wsl.exe --list --quiet | ForEach-Object {
    ($_ -replace "\x00","").Trim()
} | Where-Object { $_ -and $_ -notlike 'docker-desktop*' })
if ($LASTEXITCODE -ne 0) { throw 'Unable to list WSL distributions.' }
if (-not $Distro) {
    $Distro = $installed | Where-Object { $_ -like 'Ubuntu*' } | Select-Object -First 1
    if (-not $Distro -and $installed.Count -eq 1) { $Distro=$installed[0] }
}
if (-not $Distro -or $installed -notcontains $Distro -or $Distro -match '[/\\:]') {
    throw 'No matching WSL distribution. Choose an installed Ubuntu distribution from wsl.exe -l -v.'
}
$linuxHome = (& wsl.exe -d $Distro --exec printenv HOME | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or $linuxHome -notmatch '^/[^\\]+') { throw 'WSL distribution is unavailable.' }
$linuxHome=$linuxHome.Trim().TrimEnd('/')
if (-not $Repository) { $Repository="$linuxHome/.local/share/PyEIDORS/1.5.0" }
if (-not $Repository.StartsWith("$linuxHome/",[StringComparison]::Ordinal) -or
    $Repository -match '(^|/)\.\.?(/|$)|[\\:*?"<>|]' -or $Repository.StartsWith('/mnt/')) {
    throw 'The backend must be in a dedicated folder under the WSL home directory.'
}
function Get-BackendShare([string]$LinuxPath) {
    return ('\\wsl.localhost\' + $Distro + $LinuxPath.Replace('/','\'))
}
Write-Output "[2/4] Docker Desktop / $Distro"
$image = & (Join-Path $root 'scripts\docker-runtime.ps1')
Write-Output "Image: $image"
Write-Output '[3/4] PyEIDORS 1.5'
$share=Get-BackendShare $Repository
$marker='.pyeidors-managed-1.5.0'
if ((Test-Path -LiteralPath $share) -and -not (Test-Path -LiteralPath (Join-Path $share $marker))) {
    throw "An existing folder is protected. Use -Repository with a new WSL path. $Repository"
}
if (-not (Test-Path -LiteralPath $share)) {
    # Stage next to the target. An interrupted copy can be retried without overwriting a user's folder.
    $stagingPath = $Repository + '.install-' + [Guid]::NewGuid().ToString('N')
    $staging = Get-BackendShare $stagingPath
    & wsl.exe -d $Distro --exec mkdir -p -- $stagingPath
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create the requested WSL directory.' }
    $files = @(
        'LICENSE','pyeidors.backend.json','requirements-eithost.txt',
        'docker\runtime.env','docker\Dockerfile.eithost','docker\Dockerfile.eithost.dockerignore',
        'scripts\docker-runtime.sh','scripts\eithost-docker.sh','scripts\eithost.sh','scripts\install-eithost.sh',
        'eit_meshes\eithost_2650.npz','eit_meshes\mesh_16e_r0p025_ref10_cov0p5_domain.h5',
        'eit_meshes\mesh_16e_r0p025_ref10_cov0p5_boundaries.h5',
        'eit_meshes\mesh_16e_r0p025_ref10_cov0p5_association_table.ini',
        'examples\eithost\case\EitHost-LICENSE.txt','examples\eithost\case\case.json',
        'examples\eithost\case\lower.h5','examples\eithost\case\upper.h5',
        'examples\eithost\case\paper_inputs.h5','examples\eithost\case\paper_reference.h5'
    )
    $files += @(Get-ChildItem -LiteralPath (Join-Path $root 'src\pyeidors') -File -Recurse -Filter '*.py' | ForEach-Object {
        $_.FullName.Substring($root.TrimEnd('\').Length+1)
    })
    $created=@{}
    foreach ($relative in $files) {
        $target=Join-Path $staging $relative
        $directory=Split-Path -Parent $target
        if (-not $created.ContainsKey($directory)) {
            $null=[IO.Directory]::CreateDirectory($directory)
            $created[$directory]=$true
        }
        $source=Join-Path $root $relative
        if ($relative -eq 'pyeidors.backend.json' -and (Test-Path -LiteralPath (Join-Path $root 'runtime\wsl.backend.json'))) {
            $source=Join-Path $root 'runtime\wsl.backend.json'
        }
        [IO.File]::Copy($source,$target,$false)
    }
    [IO.File]::WriteAllText((Join-Path $staging $marker),$profileName)
    [IO.Directory]::Move($staging, $share)
}
Write-Output '[4/4] WSL / Docker / EitHost'
$json = & wsl.exe -d $Distro --cd $Repository --exec bash scripts/eithost-docker.sh doctor --profile $profileName --format json
if ($LASTEXITCODE -ne 0) {
    throw "Check Docker Desktop WSL integration in $Distro and Python 3.10 or newer. Backend check failed."
}
$result = ($json -join '') | ConvertFrom-Json
if ($result.status -ne 'ok' -or $result.profile -ne $profileName -or $result.cells -ne 2650 -or
    $result.nodes -ne 1398 -or $result.zero_control -ne $true) {
    throw 'Unexpected model or failed zero-input check.'
}
$null=[IO.Directory]::CreateDirectory($ConfigDirectory)
$file=Join-Path $ConfigDirectory 'eithost.reconstruction.json'
$config = [ordered]@{
    DistroName=$Distro
    BackendRepositoryPath=$Repository
    BackendProfile=$profileName
    UseNixDevelop=$false
} | ConvertTo-Json
[IO.File]::WriteAllText($file,$config,(New-Object System.Text.UTF8Encoding($false)))
Write-Output $config
Write-Output "PASS: $($result.docker_image), $($result.nodes) nodes, $($result.cells) cells"
Write-Output "EITHOST_RECONSTRUCTION_CONFIG=$file"
