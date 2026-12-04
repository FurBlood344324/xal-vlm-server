<#
Sunucu konteynerini (yeniden) kurar ve başlatır: Windows + Docker Desktop. run.sh'ın PowerShell karşılığı.

  Masa başında:   powershell -ExecutionPolicy Bypass -File deploy\run.ps1 [-Build] [-Gpu 1] [-Port 8001]
  ssh ile:        README "ssh ile kurulum" bölümü

API anahtarı deploy\.env'den okunur. .env yoksa:
  -ApiKeyStdin    anahtarı standart girdiden okur ve .env'i yazar (ssh borusuyla; anahtar komut satırına girmez)
  aksi hâlde      etkileşimli sorar (gizli giriş)
#>
param(
    [switch]$Build,
    [switch]$ApiKeyStdin,
    [int]$Gpu = 0,
    [int]$Port = 8000,
    [string]$Image = "xal-vlm-server:latest",
    [string]$Name = "xal-vlm-server",
    [string]$ModelsVolume = "vlm-models",
    [string]$ProfilesDir = "",
    # ssh oturumunda Docker Desktop kimlik deposu çalışmayabilir; sarmalayıcı verilebilir (ör. $HOME\.docker-ssh\d.cmd)
    [string]$Docker = $(if ($env:DOCKER_CMD) { $env:DOCKER_CMD } else { "docker" })
)
# "Stop" değil: Windows PowerShell 5.1 docker'ın stderr çıktısını (build ilerlemesi) hata sayıp keser.
# Hatalar aşağıda $LASTEXITCODE ve Fail ile açıkça yakalanıyor.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not $ProfilesDir) { $ProfilesDir = Join-Path $Root "profiles" }
$EnvFile = Join-Path $Root "deploy\.env"

function Fail($m) { Write-Error $m; exit 1 }
function Invoke-Docker { & $Docker @args; if ($LASTEXITCODE -ne 0) { Fail "docker $($args[0]) başarısız ($LASTEXITCODE)" } }

if (-not (Test-Path $EnvFile)) {
    if ($ApiKeyStdin) {
        $key = [Console]::In.ReadLine()
    } else {
        $sec = Read-Host "XANYLABELING_API_KEY" -AsSecureString
        $key = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
    }
    if (-not $key -or -not $key.Trim()) { Fail "anahtar boş" }
    # BOM'suz, LF: docker --env-file ilk satırı BOM'la okursa değişken adı bozulur
    [IO.File]::WriteAllText($EnvFile, "XANYLABELING_API_KEY=$($key.Trim())`n")
    Write-Host "yazıldı: $EnvFile"
}
if (-not (Select-String -Path $EnvFile -Pattern '^XANYLABELING_API_KEY=.+' -Quiet)) { Fail "${EnvFile}: XANYLABELING_API_KEY boş" }
if (-not (Test-Path $ProfilesDir)) { Fail "profil klasörü yok: $ProfilesDir" }

& $Docker image inspect $Image *> $null
if ($Build -or $LASTEXITCODE -ne 0) {
    Invoke-Docker build -f server/Dockerfile -t $Image .
}
& $Docker rm -f $Name *> $null
Invoke-Docker run -d --name $Name --restart unless-stopped `
    --gpus all -e "CUDA_VISIBLE_DEVICES=$Gpu" `
    -e HF_HUB_OFFLINE=1 -e HF_HOME=/models/hf --env-file $EnvFile `
    -v "${ModelsVolume}:/models:ro" -v "${ProfilesDir}:/opt/xal/profiles:ro" `
    -p "${Port}:8000" $Image
Write-Host "başladı: $Name (GPU $Gpu, port $Port). Model ~1 dk'da yüklenir: $Docker logs -f $Name"
