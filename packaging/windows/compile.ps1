[CmdletBinding()]
param([Parameter(Mandatory)][string]$Output)
$ErrorActionPreference = 'Stop'
$tools = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$compiler = Join-Path $tools 'csc.exe'
$wpf = Join-Path $tools 'WPF'
$source = Join-Path $PSScriptRoot 'Launcher.cs'
$layout = Join-Path $PSScriptRoot 'Launcher.xaml'
if (-not (Test-Path -LiteralPath $compiler)) { throw 'Build requires the Windows .NET Framework C# compiler.' }
& $compiler /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 "/out:$Output" `
    "/resource:$layout,Launcher.xaml" "/win32manifest:$PSScriptRoot\launcher.manifest" `
    /r:System.Xaml.dll /r:System.Windows.Forms.dll "/r:$wpf\PresentationCore.dll" `
    "/r:$wpf\PresentationFramework.dll" "/r:$wpf\WindowsBase.dll" $source
if ($LASTEXITCODE -ne 0) { throw 'Could not compile the Windows launcher.' }
