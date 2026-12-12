# Build Piano Notes Studio: web UI, icon and "Piano Notes Studio.exe" (in the studio folder).
#   powershell -ExecutionPolicy Bypass -File launcher\build.ps1              # build
#   powershell -ExecutionPolicy Bypass -File launcher\build.ps1 -Shortcuts   # also add Desktop + Start menu shortcuts
param([switch]$Shortcuts, [switch]$SkipWeb)

$ErrorActionPreference = 'Stop'
$launcher = $PSScriptRoot
$studio = Split-Path $launcher -Parent
$web = Join-Path $studio 'web'
$exe = Join-Path $studio 'Piano Notes Studio.exe'
$icon = Join-Path $launcher 'icon.ico'

# 1. Python (the launcher starts pythonw.exe next to it; no console window)
$python = (& python -c "import sys; print(sys.executable)").Trim()
if (-not $python) { throw 'Python was not found on PATH.' }
$pythonw = Join-Path (Split-Path $python -Parent) 'pythonw.exe'
if (-not (Test-Path $pythonw)) { $pythonw = $python }
& python -c "import webview" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing pywebview...'
    & python -m pip install pywebview
    if ($LASTEXITCODE -ne 0) { throw 'pip install pywebview failed.' }
}

# 2. Web UI
if (-not $SkipWeb) {
    Push-Location $web
    try {
        if (-not (Test-Path (Join-Path $web 'node_modules'))) {
            & npm install
            if ($LASTEXITCODE -ne 0) { throw 'npm install failed.' }
        }
        & npm run build
        if ($LASTEXITCODE -ne 0) { throw 'npm run build failed.' }
    } finally { Pop-Location }
}

# 3. Icon
& python (Join-Path $launcher 'make_icon.py') $icon | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Icon generation failed.' }

# 4. Launcher exe (C# compiler from .NET Framework, part of Windows)
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { $csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe' }
if (-not (Test-Path $csc)) { throw 'The .NET Framework C# compiler (csc.exe) was not found.' }
$config = Join-Path $env:TEMP 'PianoNotesStudioConfig.cs'
$escaped = $pythonw.Replace('\', '\\')
Set-Content -Path $config -Encoding UTF8 -Value "static class Config { public const string Python = `"$escaped`"; }"
& $csc /nologo /target:winexe /optimize+ "/win32icon:$icon" "/out:$exe" /reference:System.Windows.Forms.dll (Join-Path $launcher 'Launcher.cs') $config
if ($LASTEXITCODE -ne 0) { throw 'Compiling the launcher failed.' }
Remove-Item $config -ErrorAction SilentlyContinue
Write-Host "Built $exe"

# 5. Shortcuts
if ($Shortcuts) {
    $shell = New-Object -ComObject WScript.Shell
    $places = @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) ''))
    foreach ($place in $places) {
        $link = $shell.CreateShortcut((Join-Path $place 'Piano Notes Studio.lnk'))
        $link.TargetPath = $exe
        $link.WorkingDirectory = $studio
        $link.IconLocation = "$exe,0"
        $link.Description = 'Turn piano recordings into sheet music'
        $link.Save()
        Write-Host "Shortcut: $(Join-Path $place 'Piano Notes Studio.lnk')"
    }
}
