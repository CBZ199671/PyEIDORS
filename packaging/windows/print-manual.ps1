[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ManualHtml,
    [Parameter(Mandatory)][string]$OutputPdf,
    [string]$BrowserExe
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $ManualHtml).ProviderPath
$output = [IO.Path]::GetFullPath($OutputPdf)
if ([IO.Path]::GetExtension($output) -ne '.pdf') { throw 'Choose a .pdf file.' }
if (Test-Path -LiteralPath $output) { throw "Output already exists: $output" }
if (-not $BrowserExe) {
    $BrowserExe = @(
        (Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'),
        (Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft\Edge\Application\msedge.exe')
    ) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $BrowserExe) { throw 'Set -BrowserExe to a local Chromium-compatible browser executable.' }
$null = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($output))
$workspace = [IO.Path]::GetFullPath((Join-Path (Get-Location).ProviderPath 'tmp\pdfs'))
$job = [IO.Path]::GetFullPath((Join-Path $workspace ('print-' + [guid]::NewGuid().ToString('N'))))
$null = [IO.Directory]::CreateDirectory($job)
try {
    $localHtml = Join-Path $job 'manual.html'
    Copy-Item -LiteralPath $source -Destination $localHtml
    $arguments = @(
        '--headless', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
        '--disable-background-networking', '--disable-extensions', '--no-pdf-header-footer',
        ('--user-data-dir="' + (Join-Path $job 'profile') + '"'),
        ('--print-to-pdf="' + $output + '"'), ([Uri]::new($localHtml).AbsoluteUri)
    )
    $process = Start-Process -FilePath $BrowserExe -ArgumentList $arguments -WindowStyle Hidden -PassThru
    if (-not $process.WaitForExit(90000)) { throw 'The manual PDF job did not finish in 90 seconds.' }
    if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $output -PathType Leaf)) {
        throw "Manual print failed: $($process.ExitCode)"
    }
    Write-Output "MANUAL=$output"
} finally {
    $resolved = (Resolve-Path -LiteralPath $job).ProviderPath
    if ([IO.Path]::GetDirectoryName($resolved) -eq $workspace -and
        [IO.Path]::GetFileName($resolved) -match '^print-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $resolved -Recurse -Force -ErrorAction SilentlyContinue
    }
}
