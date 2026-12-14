# Download finished CEO parts to the PC as soon as they appear on GitHub.
# Folder: C:\Users\55h2k\Videos\4K Video Downloader+\Hindi Parts CEO11
$ErrorActionPreference = "Continue"
$GH = "C:\Users\55h2k\.ghcli\bin\gh.exe"
$Repo = "kirito143asuna7865-byte/ut-parts"
$Tag = "ut-assets-ceo11"
$Out = "C:\Users\55h2k\Videos\4K Video Downloader+\Hindi Parts CEO11"
$Log = "C:\Users\55h2k\Documents\.freebuff\UniversalTranslator\_long\download_ceo11.log"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
function Log($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Tee-Object -FilePath $Log -Append }
Log "watcher started, target $Out"
while ($true) {
  try {
    $names = & $GH release view $Tag --repo $Repo --json assets --jq '.assets[].name' 2>$null
    if ($LASTEXITCODE -eq 0 -and $names) {
      foreach ($i in 1..11) {
        $nn = "{0:D2}" -f $i
        $f1 = "Part $nn.mp4"; $f2 = "Part $nn.srt"
        if (($names -contains $f1) -and -not (Test-Path "$Out\$f1")) {
          Log "downloading $f1"
          & $GH release download $Tag --repo $Repo --pattern $f1 --pattern $f2 --dir $Out
          Log "saved $f1"
        }
      }
    }
  } catch { Log "check failed: $($_.Exception.Message)" }
  Start-Sleep -Seconds 120
}
