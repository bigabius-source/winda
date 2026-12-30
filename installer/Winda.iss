#define AppName "Winda"
#define DistDir AddBackslash(SourcePath) + "..\dist"
#define AppVersion GetEnv("LOCAL2_BUILD_VERSION")
#if AppVersion == ""
  #define AppVersion "0.4.0"
#endif

[Setup]
AppId={{B1B1C37E-2D3D-4DA5-9D0A-3F42C47A9C11}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=bigabius-source
DefaultDirName={localappdata}\Programs\Winda
DefaultGroupName=Winda
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir={#DistDir}\installer
OutputBaseFilename=Winda-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Winda.exe
CloseApplications=yes
RestartApplications=no

[InstallDelete]
Type: filesandordirs; Name: "{app}\versions\{#AppVersion}"

[Files]
Source: "{#DistDir}\Winda.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#DistDir}\active.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#DistDir}\WindaApp\*"; DestDir: "{app}\versions\{#AppVersion}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autodesktop}\Winda"; Filename: "{app}\Winda.exe"
Name: "{autoprograms}\Winda"; Filename: "{app}\Winda.exe"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\versions"

[Run]
Filename: "{app}\Winda.exe"; Description: "Launch Winda"; Flags: postinstall nowait skipifsilent
