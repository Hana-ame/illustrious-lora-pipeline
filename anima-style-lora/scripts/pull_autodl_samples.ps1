# Pull AutoDL training sample images to local machine as soon as they appear.
# Background loop: every IntervalSec seconds, list remote outputs/rank_sweep files and scp new ones.
param(
  [int]$IntervalSec = 15,
  [string]$Remote = 'root@connect.nmb1.seetacloud.com',
  [int]$Port = 39573,
  [string]$RemoteRoot = '/root/autodl-tmp/tsukiyo_run/anima-style-lora/outputs/rank_sweep',
  [string]$LocalRoot = 'E:\knowledge-base\projects\illustrious-lora-pipeline\anima-style-lora\outputs\rank_sweep',
  [switch]$Once
)

$ErrorActionPreference = 'SilentlyContinue'
$log = Join-Path $LocalRoot 'pull.log'
New-Item -ItemType Directory -Force -Path $LocalRoot | Out-Null
function Log([string]$m) { Add-Content -LiteralPath $log -Value ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) -Encoding UTF8 }
Log "puller start interval=${IntervalSec}s"

while ($true) {
  try {
    $lines = & ssh -p $Port -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 $Remote "cd $RemoteRoot 2>/dev/null && find . -type f -printf '%p|%s|%T@\n' | sort" 2>$null
    foreach ($line in $lines) {
      if ($line -notmatch '^\./(.+)\|(\d+)\|([0-9.]+)\s*$') { continue }
      $rel = $Matches[1]
      $size = [int64]$Matches[2]
      $remoteMtime = [DateTimeOffset]::FromUnixTimeMilliseconds([int64]([double]$Matches[3] * 1000)).UtcDateTime
      if ($rel -match 'eval_5seed\.log$') { continue }  # growing log, not a sample image; re-synced every loop otherwise
      $dest = Join-Path $LocalRoot ($rel -replace '/', '\')
      if (Test-Path -LiteralPath $dest) {
        $local = Get-Item -LiteralPath $dest
        # up to date only if same size AND local was written at/after remote mtime (60s slack for files fetched before scp -p)
        if ($local.Length -eq $size -and $local.LastWriteTimeUtc.AddSeconds(60) -ge $remoteMtime) { continue }
      }
      $dir = Split-Path -Parent $dest
      New-Item -ItemType Directory -Force -Path $dir | Out-Null
      & scp -p -q -P $Port -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 ("${Remote}:$RemoteRoot/$rel") $dest 2>$null
      if (Test-Path -LiteralPath $dest) {
        Log "downloaded $rel ($((Get-Item -LiteralPath $dest).Length) bytes)"
      } else {
        Log "FAILED $rel"
      }
    }
  } catch { }
  if ($Once) { break }
  Start-Sleep -Seconds $IntervalSec
}