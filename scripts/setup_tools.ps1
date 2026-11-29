# Instala las herramientas externas de desarrollo y prueba en .\tools\ (portables, sin admin).
# Versiones fijas y verificadas por SHA-256.
#
# Uso (desde la raíz del proyecto):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_tools.ps1

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # acelera Invoke-WebRequest en PowerShell 5.1

$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root "tools"

$Packages = @(
    @{
        Name   = "ffmpeg-9.0.2"
        Url    = "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-essentials_build.zip"
        Sha256 = "60f467265b1e312373dbcd92200c2618a74850f98d3d078e94296bb3fa2047ba"
        Check  = "ffmpeg-9.0.2-essentials_build\bin\ffmpeg.exe"
    },
    @{
        Name   = "mediamtx-1.21.1"
        Url    = "https://github.com/bluenviron/mediamtx/releases/download/v1.21.1/mediamtx_v1.21.1_windows_amd64.zip"
        Sha256 = "faa97974861eb75a68b5aa326c78e7e7a6f670b5ef191bace78e715130381f23"
        Check  = "mediamtx.exe"
    }
)

foreach ($p in $Packages) {
    $dest = Join-Path $Tools $p.Name
    if (Test-Path (Join-Path $dest $p.Check)) {
        Write-Host "[ok] $($p.Name) ya está instalado"
        continue
    }
    # Cada descarga va a su propia carpeta temporal y se verifica antes de extraerla.
    $dl = Join-Path $Tools "_downloads\$($p.Name)"
    New-Item -ItemType Directory -Force -Path $dl | Out-Null
    $zip = Join-Path $dl ([IO.Path]::GetFileName($p.Url))
    Write-Host "[..] Descargando $($p.Name)"
    Invoke-WebRequest -Uri $p.Url -OutFile $zip -UseBasicParsing

    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    if ($hash -ne $p.Sha256) {
        Remove-Item $zip -Force
        throw "SHA-256 incorrecto para $($p.Name): $hash (esperado $($p.Sha256))"
    }
    Write-Host "[ok] SHA-256 verificado"

    Expand-Archive -Path $zip -DestinationPath $dest -Force
    Remove-Item $dl -Recurse -Force
    Write-Host "[ok] $($p.Name) instalado en $dest"
}

$Ffmpeg = Join-Path $Tools "ffmpeg-9.0.2\ffmpeg-9.0.2-essentials_build\bin\ffmpeg.exe"
$Mediamtx = Join-Path $Tools "mediamtx-1.21.1\mediamtx.exe"
& $Ffmpeg -hide_banner -version | Select-Object -First 1
& $Mediamtx --help 2>&1 | Select-Object -First 1
