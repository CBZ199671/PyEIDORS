; Build only through build-setup.ps1 with the clean portable ZIP.
#ifndef Payload
  #error Use build-setup.ps1
#endif

[Setup]
AppId=PyEIDORS.1.5.Windows.CPU.x64
AppName=PyEIDORS 1.5 Windows CPU
AppVersion=1.5.0
AppVerName=PyEIDORS 1.5 Windows CPU 1.5.0
AppPublisher=PyEIDORS contributors
AppSupportURL=https://github.com/CBZ199671/PyEIDORS/issues
AppUpdatesURL=https://github.com/CBZ199671/PyEIDORS/releases
VersionInfoVersion=1.5.0.0
VersionInfoDescription=PyEIDORS 1.5 Windows CPU Setup
DefaultDirName={localappdata}\Programs\PyEIDORS-1.5
DefaultGroupName=PyEIDORS 1.5
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AllowNetworkDrive=no
AllowRootDirectory=no
DisableProgramGroupPage=yes
DisableDirPage=no
DisableWelcomePage=no
WizardStyle=modern dynamic
ShowLanguageDialog=yes
LanguageDetectionMethod=none
UsePreviousLanguage=no
UsePreviousAppDir=yes
CloseApplications=no
RestartApplications=no
AlwaysShowDirOnReadyPage=yes
UninstallFilesDir={localappdata}\PyEIDORS\1.5\Installer
UninstallDisplayIcon={app}\PyEIDORS.exe
Uninstallable=not IsPortable
CreateUninstallRegKey=not IsPortable
UninstallDisplayName=PyEIDORS 1.5 Windows CPU 1.5.0
OutputBaseFilename=PyEIDORS-1.5.0-Windows-x64-CPU-Setup
OutputDir={#SetupOutput}
Compression=lzma2/normal
SolidCompression=yes
DiskSpanning=no
ChangesAssociations=no
ChangesEnvironment=no
#ifndef NoIcon
SetupIconFile={#SetupIcon}
#endif

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "zh"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[CustomMessages]
en.StartApp=Open PyEIDORS 1.5
zh.StartApp=打开 PyEIDORS 1.5
en.WrongDir=Select a short, empty folder on a local drive. For an update, use the original setup folder. Keep existing data and portable copies separate.
zh.WrongDir=请选择本地磁盘上较短的空目录。更新时请使用原安装目录。请保留已有数据，便携版本应另行存放。
en.CloseApp=Close PyEIDORS 1.5 and any running workers, then retry. Save your work before continuing.
zh.CloseApp=请先保存工作，关闭 PyEIDORS 1.5 及正在使用的后端，随后重试。

[Messages]
en.WelcomeLabel2=Close PyEIDORS 1.5 and back up your work before installing for this user.
zh.WelcomeLabel2=安装前请关闭 PyEIDORS 1.5 并备份已有工作。本程序仅为当前用户安装。
en.FinishedLabel=Run Reconstruct → View result to try round 549 without hardware. In EitHost, choose Help → PyEIDORS guide and select this installation folder.
zh.FinishedLabel=运行“重构 → 查看结果”即可无硬件体验第 549 轮。如需使用 EitHost，请在帮助菜单的 PyEIDORS 使用指南中选择本安装目录。

[Files]
Source: "{#Payload}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\PyEIDORS 1.5"; Filename: "{app}\PyEIDORS.exe"; WorkingDir: "{app}"; Check: not IsPortable

[Run]
Filename: "{app}\PyEIDORS.exe"; WorkingDir: "{app}"; Description: "{cm:StartApp}"; Flags: nowait postinstall skipifsilent unchecked; Check: not IsPortable

[Code]
function IsPortable: Boolean;
begin
  Result := ExpandConstant('{param:PORTABLE|0}') = '1';
end;

function HasEntries(Dir: String): Boolean;
var
  Item: TFindRec;
begin
  Result := False;
  if FindFirst(AddBackslash(Dir) + '*', Item) then
  begin
    try
      repeat
        if (Item.Name <> '.') and (Item.Name <> '..') then
        begin
          Result := True;
          Break;
        end;
      until not FindNext(Item);
    finally
      FindClose(Item);
    end;
  end;
end;

function CheckFolder: String;
var
  Dest, Previous: String;
begin
  Result := CustomMessage('WrongDir');
  Dest := RemoveBackslashUnlessRoot(ExpandFileName(WizardDirValue));
  if (Length(Dest) > {#MaxRoot}) or (Length(Dest) < 4) or
     (Copy(Dest, 2, 2) <> ':\') then Exit;
  Previous := GetPreviousData('InstalledDirectory', '');
  if (not IsPortable) and (Previous <> '') and DirExists(Previous) and
     (CompareText(Previous, Dest) <> 0) then Exit;
  if DirExists(Dest) and HasEntries(Dest) then
  begin
    if IsPortable or (Previous = '') or (CompareText(Previous, Dest) <> 0) or
       (not FileExists(AddBackslash(Dest) + 'PyEIDORS.exe')) or
       (not FileExists(AddBackslash(Dest) + 'pyeidors.backend.json')) then Exit;
  end;
  Result := '';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Problem: String;
begin
  Result := True;
  if CurPageID <> wpSelectDir then Exit;
  Problem := CheckFolder;
  if Problem <> '' then
  begin
    SuppressibleMsgBox(Problem, mbError, MB_OK, IDOK);
    Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ExePath: String;
  TestFile: TFileStream;
begin
  Result := CheckFolder;
  if Result <> '' then Exit;
  ExePath := AddBackslash(WizardDirValue) + 'PyEIDORS.exe';
  if FileExists(ExePath) then
  begin
    try
      TestFile := TFileStream.Create(ExePath, fmOpenReadWrite or fmShareExclusive);
      TestFile.Free;
    except
      Result := CustomMessage('CloseApp');
    end;
  end;
end;

procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  if not IsPortable then
    SetPreviousData(PreviousDataKey, 'InstalledDirectory', RemoveBackslashUnlessRoot(ExpandConstant('{app}')));
end;
