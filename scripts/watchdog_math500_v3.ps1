# Watchdog for the MATH-500 level-5 run (mctsv8_vpw_v3, rollouts=6, llm=deepseek).
#
# Restarts scripts/run_generate_api.py whenever it exits before all problems are done.
# Finished problems are skipped on restart (generation.json); the problem that was running
# when the process died is redone from scratch.
#
# Stop it:  create the file <LogDir>\STOP   or   Stop-ScheduledTask -TaskName MATH500_L5_V3_R6
# Keep this file ASCII-only: Windows PowerShell 5.1 misreads UTF-8 without BOM.

$ErrorActionPreference = "Stop"

$Repo          = "D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev"
$Python        = Join-Path $Repo "prompt_methods\bg-mcts\.venv_deepseek\Scripts\python.exe"
$OutRoot       = Join-Path $Repo "newoutputs"
$Desc          = "math500_level5_v3_r6"
$Total         = 134
$MaxNoProgress = 3     # consecutive runs that finish no new problem before giving up

$RunDir   = Join-Path $OutRoot "desc=$Desc\data=math500_level5\llm=deepseek\prompt_method=mctsv8_vpw_v3"
$GenFile  = Join-Path $RunDir "generation.json"
$LogDir   = Join-Path $OutRoot "watchdog_$Desc"
$WatchLog = Join-Path $LogDir "watchdog.log"
$StopFile = Join-Path $LogDir "STOP"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log($Message) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" | Add-Content -Path $WatchLog -Encoding UTF8
}

function Get-DoneCount($Previous) {
    try {
        $text = & $Python -I (Join-Path $Repo "scripts\count_done.py") $GenFile 2>&1
        return [int]("$text".Trim())
    } catch {
        Write-Log "could not count finished problems: $_"
        return $Previous
    }
}

# Only one watchdog at a time (logon trigger + manual start must not double-run the job).
$created = $false
$mutex = New-Object System.Threading.Mutex($true, "Global\MATH500_L5_V3_R6_WATCHDOG", [ref]$created)
if (-not $created) {
    Write-Log "another watchdog already runs; exiting"
    exit 0
}

# Keep the machine awake while this script runs (released automatically when it exits).
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED = 0x80000001. The hex literal parses as a negative Int32
# in PowerShell, so pass the UInt32 value in decimal.
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)

try {
    $done = Get-DoneCount 0
    Write-Log "watchdog started: $done/$Total problems already done"
    $noProgress = 0
    $attempt = 0

    while ($done -lt $Total) {
        if (Test-Path $StopFile) { Write-Log "STOP file found; exiting"; break }
        if ($noProgress -ge $MaxNoProgress) {
            Write-Log "giving up: $noProgress consecutive runs finished no new problem ($done/$Total done). Check the err logs."
            break
        }

        $attempt++
        $stamp  = Get-Date -Format "yyyyMMdd_HHmmss"
        $outLog = Join-Path $LogDir "run_${stamp}_out.log"
        $errLog = Join-Path $LogDir "run_${stamp}_err.log"
        $env:PYTHONUNBUFFERED = "1"
        $RunArgs = @(
            "-I", "scripts/run_generate_api.py",
            "data=math500_level5", "llm=deepseek", "prompt_method=mctsv8_vpw_v3",
            "prompt_method.mcts_rollouts=6",
            "output_root=$($OutRoot -replace '\\', '/')",
            "desc=$Desc"
        )
        $proc = Start-Process -FilePath $Python -ArgumentList $RunArgs -WorkingDirectory $Repo `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
        Write-Log "attempt $attempt started pid=$($proc.Id) done=$done/$Total"

        while (-not $proc.HasExited) {
            Start-Sleep -Seconds 10
            if (Test-Path $StopFile) {
                Write-Log "STOP file found; killing pid $($proc.Id)"
                Stop-Process -Id $proc.Id -Force
                break
            }
        }
        $proc.WaitForExit()
        $code = $proc.ExitCode

        $new = Get-DoneCount $done
        Write-Log "attempt $attempt exited code=$code done=$new/$Total"
        if (Test-Path $StopFile) { break }

        if ($new -gt $done) {
            $noProgress = 0
        } else {
            $noProgress++
            Start-Sleep -Seconds ([Math]::Min(60 * $noProgress, 600))   # back off before retrying
        }
        $done = $new
    }

    if ($done -ge $Total) { Write-Log "all $Total problems complete" }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
