# SENTINEL daily shadow run: clean -> IV -> danger signals -> calm/stressed -> frozen D report.
# Run in the evening AFTER your usual EC2 sync.  Usage:  E:\sentinel\run_shadow.ps1 2026-10-16
param([string]$Day = (Get-Date -Format "yyyy-MM-dd"))
$py = "E:\sentinel\env\Scripts\python.exe"
Set-Location E:\sentinel\src
$steps = @(
  @("daily_pipeline.py", "--today"),
  @("build_iv.py"),
  @("toxicity_features.py"),
  @("regime_hmm.py"),
  @("shadow_daily.py", $Day)
)
foreach ($s in $steps) {
  Write-Host "`n>>> $($s -join ' ')" -ForegroundColor Cyan
  & $py @s
  if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED: $($s[0]) failed - paste the error." -ForegroundColor Red; return }
}
Write-Host "`nShadow report saved: E:\sentinel\reports\shadow\report_$Day.txt" -ForegroundColor Green
