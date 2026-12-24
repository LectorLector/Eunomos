; Inno Setup 6. The models are not in the installer: the program downloads them on first start.
#define MyVersion "1.4.0"

[Setup]
AppId={{7C1B0A52-6E3D-4F0B-9B57-2D4C8E61A9F3}
AppName=Eunomos
AppVersion={#MyVersion}
AppPublisher=Eunomos
; Everything the program writes stays in its own folder, so the folder must be writable without admin rights.
DefaultDirName={localappdata}\Programs\Eunomos
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputBaseFilename=Eunomos_Setup_{#MyVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\Eunomos.exe
SetupIconFile=Eunomos.ico

[Languages]
Name: "tw"; MessagesFile: "ChineseTraditional.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
tw.RemoveModels=要一起刪掉下載的 AI 模型嗎？大約 3.6 GB。%n%n你的專案、輸出的音樂和設定會留在原本的資料夾，不會刪。
en.RemoveModels=Also delete the downloaded AI models (about 3.6 GB)?%n%nYour projects, exported music and settings stay in the folder.
tw.NeedWritable=Eunomos 會把模型和專案都存在自己的資料夾裡，這個位置不能寫入。請換一個資料夾。
en.NeedWritable=Eunomos keeps its models and projects in its own folder, and this location is not writable. Please choose another folder.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; An update must not leave old program files behind. Models, plugins, projects and settings are untouched.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Eunomos\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Eunomos"; Filename: "{app}\Eunomos.exe"
Name: "{autodesktop}\Eunomos"; Filename: "{app}\Eunomos.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Eunomos.exe"; Description: "{cm:LaunchProgram,Eunomos}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; 自動存檔（cache\autosave）是使用者的東西，不刪
Type: filesandordirs; Name: "{app}\cache\stems_cache"
Type: filesandordirs; Name: "{app}\cache\work"
Type: dirifempty; Name: "{app}\cache"
Type: filesandordirs; Name: "{app}\logs"

[Code]
function NextButtonClick(CurPageID: Integer): Boolean;
var
  Probe: String;
begin
  Result := True;
  if CurPageID = wpSelectDir then begin
    Probe := AddBackslash(WizardDirValue) + '.write_test';
    if not (ForceDirectories(WizardDirValue) and SaveStringToFile(Probe, 'x', False)) then begin
      MsgBox(CustomMessage('NeedWritable'), mbError, MB_OK);
      Result := False;
    end else
      DeleteFile(Probe);
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(ExpandConstant('{app}\models')) then
    if SuppressibleMsgBox(CustomMessage('RemoveModels'), mbConfirmation, MB_YESNO, IDNO) = IDYES then
      DelTree(ExpandConstant('{app}\models'), True, True, True);
end;
