# Register (and start) the Windows scheduled task that runs the watchdog.
#   Register + start:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_watchdog_task.ps1
#   Remove:            Unregister-ScheduledTask -TaskName MATH500_L5_V3_R6 -Confirm:$false
# The task also starts at logon; the watchdog exits at once when all problems are done.
# ASCII-only on purpose (Windows PowerShell 5.1).

$ErrorActionPreference = "Stop"

$TaskName = "MATH500_L5_V3_R6"
$Script   = "D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\scripts\watchdog_math500_v3.ps1"
$User     = "$env:USERDOMAIN\$env:USERNAME"

$action   = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Script`""
$trigger  = New-ScheduledTaskTrigger -AtLogOn -User $User
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1)

# S4U keeps the task running after logoff without storing a password; fall back to
# "only while logged on" if Windows refuses it for this account.
try {
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType S4U -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
        -Settings $settings -Principal $principal -Force | Out-Null
    Write-Output "registered $TaskName (S4U: runs whether or not you are logged on)"
} catch {
    Write-Output "S4U refused ($($_.Exception.Message)); using interactive logon"
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
        -Settings $settings -Principal $principal -Force | Out-Null
    Write-Output "registered $TaskName (interactive: stops if you log off)"
}

Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 3
Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State | Format-Table -AutoSize | Out-String | Write-Output
