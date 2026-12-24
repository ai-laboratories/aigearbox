param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Distro = 'AIGearbox'
$Port = if ($env:AIGEARBOX_PORT) { $env:AIGEARBOX_PORT } else { '3067' }
$Home_ = Join-Path $env:ProgramData 'AIGearbox'
$Bin = Join-Path $Home_ 'bin'
$Task = 'AIGearbox'
$Script = 'https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.ps1'
$LinuxScript = 'https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.sh'
$Rootfs = 'https://cloud-images.ubuntu.com/wsl/releases/24.04/current/ubuntu-noble-wsl-amd64-24.04lts.rootfs.tar.gz'
$LeastDriver = 580

function Say($m) { Write-Host "AIGearbox: $m" }
function Fail($m) { Write-Host "AIGearbox: $m" -ForegroundColor Red; exit 1 }
function Wsl([string[]]$a) { $o = & wsl.exe @a 2>&1 | Out-String; return ($o -replace "`0", '') }

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Say 'asking to run as administrator'
    $cmd = "irm $Script | iex"
    if ($Uninstall) { $cmd = "& ([scriptblock]::Create((irm $Script))) -Uninstall" }
    Start-Process powershell.exe -Verb RunAs -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-NoExit', '-Command', $cmd
    exit 0
}

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $Task -Confirm:$false -ErrorAction SilentlyContinue
    if ((Wsl @('-l', '-q')) -match "(?m)^$Distro\s*$") { & wsl.exe --unregister $Distro | Out-Null }
    $path = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    [Environment]::SetEnvironmentVariable('Path', (($path -split ';') | Where-Object { $_ -and $_ -ne $Bin }) -join ';', 'Machine')
    Remove-Item -Recurse -Force $Home_ -ErrorAction SilentlyContinue
    Say 'removed, with its Linux and its models'
    exit 0
}

$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if (-not $smi) { Fail "no NVIDIA driver found (nvidia-smi). AIGearbox runs on an NVIDIA graphics card: install its driver, $LeastDriver or newer, then run this again" }
$driver = (& nvidia-smi.exe --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1).Trim()
$card = (& nvidia-smi.exe --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1).Trim()
if ([int]($driver.Split('.')[0]) -lt $LeastDriver) { Fail "the NVIDIA driver is $driver; AIGearbox needs $LeastDriver or newer (CUDA 13)" }
Say "graphics card: $card, driver $driver"

$status = Wsl @('--status')
if ($LASTEXITCODE -ne 0 -or $status -match 'not installed|is not enabled') {
    Say 'turning on WSL2 (Windows Subsystem for Linux)'
    & wsl.exe --install --no-distribution | Out-Null
    Say 'WSL2 is on. Restart Windows, then run the same command again to finish'
    exit 0
}
& wsl.exe --set-default-version 2 | Out-Null

if (-not ((Wsl @('-l', '-q')) -match "(?m)^$Distro\s*$")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Home_ 'wsl') | Out-Null
    $tar = Join-Path $env:TEMP 'aigearbox-ubuntu-24.04.tar.gz'
    Say 'fetching its Linux (Ubuntu 24.04)'
    Invoke-WebRequest -Uri $Rootfs -OutFile $tar -UseBasicParsing
    & wsl.exe --import $Distro (Join-Path $Home_ 'wsl') $tar --version 2 | Out-Null
    Remove-Item -Force $tar -ErrorAction SilentlyContinue
    if ($LASTEXITCODE -ne 0) { Fail 'its Linux could not be made in WSL2' }
}

Say 'installing the engine in its Linux (Docker, NVIDIA container toolkit, the engine: several minutes the first time)'
& wsl.exe -d $Distro -u root -- sh -c "apt-get update -qq >/dev/null 2>&1; command -v curl >/dev/null || apt-get install -y -qq curl ca-certificates >/dev/null; curl -fsSL $LinuxScript | AIGEARBOX_PORT=$Port AIGEARBOX_WINDOWS=1 sh"
if ($LASTEXITCODE -ne 0) { Fail 'the engine could not be installed in its Linux (its words above say why)' }

$keep = "service docker start >/dev/null 2>&1 || systemctl start docker >/dev/null 2>&1; docker start aigearbox >/dev/null 2>&1; exec sleep infinity"
$action = New-ScheduledTaskAction -Execute 'wsl.exe' -Argument "-d $Distro -u root -- sh -c `"$keep`""
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -Hidden
Register-ScheduledTask -TaskName $Task -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $Task

New-Item -ItemType Directory -Force -Path $Bin | Out-Null
Set-Content -Path (Join-Path $Bin 'aigearbox.cmd') -Encoding ASCII -Value "@wsl.exe -d $Distro -u root -- docker exec -i aigearbox /opt/aigearbox/aigearbox %*"
$path = [Environment]::GetEnvironmentVariable('Path', 'Machine')
if (-not (($path -split ';') -contains $Bin)) { [Environment]::SetEnvironmentVariable('Path', "$path;$Bin", 'Machine') }
$env:Path = "$env:Path;$Bin"

$ready = $false
for ($i = 0; $i -lt 60 -and -not $ready; $i++) {
    try { Invoke-WebRequest -Uri "http://127.0.0.1:$Port/readyz" -UseBasicParsing -TimeoutSec 3 | Out-Null; $ready = $true } catch { Start-Sleep -Seconds 2 }
}
if (-not $ready) { Fail "the engine did not answer on 127.0.0.1:$Port within two minutes (aigearbox.cmd or: wsl -d $Distro -u root -- docker logs aigearbox)" }

Write-Host ''
Write-Host "AIGearbox is running on http://127.0.0.1:$Port (OpenAI-compatible API at http://127.0.0.1:$Port/v1), and starts again at each sign-in."
Write-Host ''
Write-Host '  aigearbox suggest main                                         the models that fit this machine'
Write-Host '  aigearbox pull hf ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M       fetch one'
Write-Host '  aigearbox licence accept hf.co/ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M'
Write-Host '  aigearbox run hf.co/ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M     talk with it'
Write-Host '  aigearbox help                                                 every command'
Write-Host ''
Write-Host '(open a new terminal for the aigearbox command)'
