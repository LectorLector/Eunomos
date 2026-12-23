<#
Builds dist\Eunomos (the whole program folder, without the models) and the installer.

  -Runtime  folder that already holds bin\, sounds\ and plugins\ (see packaging\RUNTIME.md)
  -Python   python.exe of a venv with: pip install -e ".[audio,gui]" pyinstaller
Pure ASCII on purpose: Windows PowerShell 5 reads files without BOM as ANSI.
#>
param(
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$Python,
    [string]$Iscc = "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    [switch]$SkipInstaller
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..").Path
$App = "$Root\dist\Eunomos"

Push-Location $Root
try {
    # PyInstaller writes its log to stderr
    $ErrorActionPreference = "Continue"
    & $Python -m PyInstaller --noconfirm --clean "$PSScriptRoot\Eunomos.spec" 2>&1 | ForEach-Object { "$_" }
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
} finally { Pop-Location }

Write-Host "Copying runtime"
$ll = "$App\bin\llama"; New-Item -ItemType Directory -Force $ll | Out-Null
$keep = "llama-server.exe", "llama-server-impl.dll", "llama-quantize.exe", "llama-quantize-impl.dll",
    "llama-common.dll", "llama.dll", "mtmd.dll", "libomp.dll", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll"
foreach ($n in $keep) { Copy-Item "$Runtime\bin\llama\$n" $ll }
Copy-Item "$Runtime\bin\llama\ggml-cpu-*.dll" $ll

$fs = (Get-ChildItem "$Runtime\bin\fluidsynth" -Recurse -Filter fluidsynth.exe | Select-Object -First 1).DirectoryName
New-Item -ItemType Directory -Force "$App\bin\fluidsynth", "$App\bin\ffmpeg" | Out-Null
Copy-Item "$fs\*" "$App\bin\fluidsynth"
Copy-Item "$Runtime\bin\ffmpeg\*" "$App\bin\ffmpeg"
Copy-Item -Recurse "$Runtime\sounds" "$App\sounds"
Copy-Item -Recurse "$Runtime\plugins" "$App\plugins"

# A clean Windows has no Visual C++ runtime. Put it beside every program that needs it.
$vc = Split-Path (& $Python -c "import PySide6; print(PySide6.__file__)")
foreach ($d in $ll, "$App\bin\fluidsynth", "$App\bin\ffmpeg") {
    foreach ($n in "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140_1.dll", "msvcp140_2.dll",
        "msvcp140_codecvt_ids.dll") { Copy-Item "$vc\$n" $d }
}

Write-Host "Copying licences"
$lic = "$App\licenses"
Copy-Item -Recurse "$PSScriptRoot\licenses" $lic
$site = Split-Path $vc
Get-ChildItem "$site\*.dist-info" -Directory | Where-Object { $_.Name -notmatch '^(pytest|pip|setuptools|iniconfig|pluggy|eunomos)' } | ForEach-Object {
    $to = "$lic\python\$($_.Name -replace '\.dist-info$')"
    $src = @(Get-ChildItem $_.FullName -Recurse -File | Where-Object { $_.Name -match 'licen|copying|notice' -or $_.DirectoryName -match '\\licenses' })
    if ($src) { New-Item -ItemType Directory -Force $to | Out-Null; $src | Copy-Item -Destination $to }
}
Copy-Item "$Runtime\sounds\*License*" $lic
# The source must match the program that was just built, so take the working tree, committed or not. The real index is untouched.
$env:GIT_INDEX_FILE = Join-Path ([IO.Path]::GetTempPath()) "eunomos_source_index"
try {
    if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
    git -C $Root -c core.safecrlf=false add -A -- . ":(exclude)docs/media"  # tutorial videos stay out of the installer
    if ($LASTEXITCODE -ne 0) { throw "git add failed" }
    $tree = git -C $Root write-tree
    git -C $Root archive --format=zip -o "$lic\Eunomos-source.zip" $tree
    if ($LASTEXITCODE -ne 0) { throw "git archive failed" }
} finally { Remove-Item $env:GIT_INDEX_FILE -ErrorAction SilentlyContinue; Remove-Item Env:GIT_INDEX_FILE }

$size = (Get-ChildItem $App -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("Program folder: {0:N0} MB" -f $size)
if ($SkipInstaller) { return }
& $Iscc /Qp "/O$Root\dist" "$PSScriptRoot\Eunomos.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-ChildItem "$Root\dist\*.exe" | ForEach-Object { "{0}  {1:N0} MB  {2}" -f $_.Name, ($_.Length / 1MB), (Get-FileHash $_.FullName).Hash }
