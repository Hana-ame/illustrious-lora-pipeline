# Pull AutoDL training sample images to local machine as soon as they appear.
# Background loop: every IntervalSec seconds, list remote outputs/rank_sweep files and scp new ones.
param(
  [int]$IntervalSec = 15,
  [string]$Remote = 'root@connect.nmb1.seetacloud.com',
  [int]$Port = 39573,
  [string]$RemoteRoot = '/root/autodl-tmp/tsukiyo_run/anima-style-lora/outputs/rank_sweep',
  [string]$LocalRoot = 'E:\knowledge-base\projects\illustrious-lora-pipeline\anima-style-lora\outputs\rank_sweep'
)

$ErrorActionPreference = 'SilentlyContinue'
$log = Join-Path $LocalRoot 'pull.log'
New-Item -ItemType Directory -Force -Path $LocalRoot | Out-Null
function Log([string]$m) { Add-Content -LiteralPath $log -Value ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) -Encoding UTF8 }
Log "puller start interval=${IntervalSec}s"

while ($true) {
  try {
    $lines = & ssh -p $Port -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 $Remote "cd $RemoteRoot 2>/dev/null && find . -type f -printf '%p|%s\n' | sort" 2>$null
    foreach ($line in $lines) {
      if ($line -notmatch '^\./(.+)\|(\d+)\s*$') { continue }
      $rel = $Matches[1]
      $size = [int64]$Matches[2]
      if ($rel -match 'eval_5seed\.log$') { continue }  # growing log, not a sample image; re-synced every loop otherwise
      $dest = Join-Path $LocalRoot ($rel -replace '/', '\')
      if ((Test-Path -LiteralPath $dest) -and ((Get-Item -LiteralPath $dest).Length -eq $size)) { continue }
      $dir = Split-Path -Parent $dest
      New-Item -ItemType Directory -Force -Path $dir | Out-Null
      & scp -q -P $Port -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 ("${Remote}:$RemoteRoot/$rel") $dest 2>$null
      if (Test-Path -LiteralPath $dest) {
        Log "downloaded $rel ($((Get-Item -LiteralPath $dest).Length) bytes)"
      } else {
        Log "FAILED $rel"
      }
    }
  } catch { }
  Start-Sleep -Seconds $IntervalSec
}