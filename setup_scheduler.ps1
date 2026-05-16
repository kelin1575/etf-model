# ETF 추천 시스템 — Windows 작업 스케줄러 등록 스크립트
# 실행: powershell -ExecutionPolicy Bypass -File setup_scheduler.ps1

$taskName    = "ETF_Daily_Recommender"
$batFile     = "D:\claude.ai\invest\etf_model\run_daily.bat"
$triggerTime = "08:00"

# 기존 작업 제거
Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue

# 평일(월~금) 오전 8시 트리거
$trigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday `
    -At $triggerTime

# cmd로 bat 파일 실행
$action = New-ScheduledTaskAction `
    -Execute "cmd.exe" `
    -Argument "/c `"$batFile`""

# 로그인 여부와 무관하게 실행, 최대 1시간 허용
$settings = New-ScheduledTaskSettingsSet `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -RunOnlyIfNetworkAvailable `
    -StartWhenAvailable

Register-ScheduledTask `
    -TaskName $taskName `
    -Trigger $trigger `
    -Action $action `
    -Settings $settings `
    -RunLevel Highest `
    -Force

Write-Host ""
Write-Host "등록 완료: '$taskName'"
Write-Host "실행 시간: 평일 오전 $triggerTime"
Write-Host "배치 파일: $batFile"
Write-Host ""
Write-Host "확인: Get-ScheduledTask -TaskName '$taskName'"
Write-Host "수동 실행 테스트: Start-ScheduledTask -TaskName '$taskName'"
