param(
    [Parameter(Mandatory=$true)][ValidateSet('Web','Desktop')][string]$Mode,
    [switch]$CheckOnly,
    [switch]$OpenOnly,
    [switch]$StopOnly,
    [ValidatePattern('^[0-9a-f]{32}$')][string]$ReleaseDesktop
)

$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$taskStart = Join-Path $PSScriptRoot 'start_demo.ps1'
$taskDesktop = Join-Path $PSScriptRoot 'start_desktop.ps1'
$taskStop = Join-Path $PSScriptRoot 'stop_demo.ps1'
$taskUrl = 'http://127.0.0.1:5100/'

if ($StopOnly -and ($Mode -ne 'Web' -or $OpenOnly)) { throw 'StopOnly requires Web mode.' }
if ($CheckOnly) {
    if ($Mode -eq 'Web') { & $taskStart -CheckOnly -NoBrowser }
    else { & $taskDesktop -CheckOnly }
    exit $LASTEXITCODE
}

$taskCache = Join-Path $taskRoot 'cache\launcher'
New-Item -ItemType Directory -Path $taskCache -Force | Out-Null
$taskStatePath = Join-Path $taskCache 'workbench_sessions.json'

function Get-ProcessStamp([int]$ProcessId) {
    try {
        $process = Get-Process -Id $ProcessId -ErrorAction Stop
        return $process.StartTime.ToUniversalTime().Ticks.ToString()
    } catch {
        return $null
    }
}

function Test-Active($Lease) {
    if ($null -eq $Lease) { return $false }
    return $Lease.stamp -and ((Get-ProcessStamp $Lease.pid) -eq $Lease.stamp)
}

function Save-Sessions($State) {
    $temporary = $taskStatePath + '.tmp'
    $json = ConvertTo-Json -InputObject $State -Depth 4 -Compress
    [IO.File]::WriteAllText($temporary, $json)
    if ([IO.File]::Exists($taskStatePath)) {
        [IO.File]::Replace($temporary, $taskStatePath, [NullString]::Value)
    } else {
        [IO.File]::Move($temporary, $taskStatePath)
    }
}

function Get-DesktopStopFile([string]$Token) {
    if ($Token -notmatch '^[0-9a-f]{32}$') { throw 'Invalid desktop session token.' }
    return Join-Path $taskCache ('desktop-stop-' + $Token)
}

function Remove-DesktopStopFile([string]$Token) {
    $stopFile = Get-DesktopStopFile $Token
    if (Test-Path -LiteralPath $stopFile -PathType Leaf) { Remove-Item -LiteralPath $stopFile }
}

function Test-StandaloneDesktop {
    # A desktop launched directly by the advanced installer owns its own lifetime.
    $instance = Join-Path $taskRoot 'cache\desktop\instance_5100.json'
    if (-not (Test-Path -LiteralPath $instance -PathType Leaf)) { return $false }
    try {
        $info = Get-Content -LiteralPath $instance -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($info.status -eq 'closed' -or $info.launcher_session -or $info.url -ne $taskUrl) { return $false }
        $process = Get-Process -Id $info.pid -ErrorAction Stop
        return $process.ProcessName -in @('pythonw', 'python') -and
            $process.StartTime.ToUniversalTime() -le (Get-Item -LiteralPath $instance).LastWriteTimeUtc
    } catch {
        return $false
    }
}

function Stop-IdleServices($State) {
    if ($State.Web -or $State.Desktop -or (Test-StandaloneDesktop)) { return }
    & $taskStop
}

$taskDigest = [Security.Cryptography.SHA256]::Create()
try {
    $taskKeyBytes = [Text.Encoding]::Unicode.GetBytes($taskRoot.ToUpperInvariant())
    $taskKey = [BitConverter]::ToString($taskDigest.ComputeHash($taskKeyBytes)).Replace('-', '').Substring(0, 24)
} finally {
    $taskDigest.Dispose()
}
$taskLock = [Threading.Mutex]::new($false, ('Local\KATWorkbench_' + $taskKey))
$taskLockHeld = $false
try {
    try { $taskLockHeld = $taskLock.WaitOne([TimeSpan]::FromMinutes(3)) }
    catch [Threading.AbandonedMutexException] { $taskLockHeld = $true }
    if (-not $taskLockHeld) { throw 'Another workbench action is still running.' }

    $state = @{Web=$null; Desktop=$null}
    if (Test-Path -LiteralPath $taskStatePath -PathType Leaf) {
        $stored = Get-Content -LiteralPath $taskStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
        $state.Web = $stored.Web
        $state.Desktop = $stored.Desktop
    }
    if (-not (Test-Active $state.Web)) { $state.Web = $null }

    if ($ReleaseDesktop) {
        if ($state.Desktop -and $state.Desktop.token -eq $ReleaseDesktop) {
            $state.Desktop = $null
            Stop-IdleServices $state
            Save-Sessions $state
        }
        Remove-DesktopStopFile $ReleaseDesktop
        return
    }

    if ($state.Desktop -and -not (Test-Active $state.Desktop)) {
        Remove-DesktopStopFile $state.Desktop.token
        $state.Desktop = $null
        Stop-IdleServices $state
        Save-Sessions $state
    }

    if ($Mode -eq 'Web' -and $state.Web) {
        if ($OpenOnly) {
            Start-Process $taskUrl
        } else {
            $state.Web = $null
            Stop-IdleServices $state
            Save-Sessions $state
            Write-Host 'Web mode stopped.'
        }
        return
    }
    if ($StopOnly) { return }
    if ($Mode -eq 'Desktop' -and $state.Desktop) {
        [IO.File]::WriteAllText((Get-DesktopStopFile $state.Desktop.token), '')
        return
    }

    # Show the desktop splash during the checks. Only publish its session after
    # both services pass, so the window cannot navigate to an unverified port.
    $desktopProcess = $null
    try {
        if ($Mode -eq 'Desktop') {
            $token = [Guid]::NewGuid().ToString('N')
            $desktopProcess = & $taskDesktop -LauncherSession $token -PassThru
            $stamp = Get-ProcessStamp $desktopProcess.Id
            if (-not $stamp) { throw 'Desktop process exited during startup.' }
        }
        $startup = @(& $taskStart -NoBrowser -PassThru)
        if ($LASTEXITCODE -ne 0) { throw 'Workbench services did not start.' }
        $ready = $startup | Select-Object -Last 1
        if ($ready.service -ne 'kat-backend' -or -not $ready.runtime_pid) {
            throw 'Workbench startup did not return its process identity.'
        }
    } catch {
        if ($desktopProcess -and (Get-ProcessStamp $desktopProcess.Id) -eq $stamp) {
            [IO.File]::WriteAllText((Get-DesktopStopFile $token), '')
        }
        throw
    }

    if ($Mode -eq 'Desktop') {
        if ((Get-ProcessStamp $desktopProcess.Id) -ne $stamp) {
            Stop-IdleServices $state
            return
        }
        $state.Desktop = @{pid=$desktopProcess.Id; stamp=$stamp; token=$token}
        try {
            Save-Sessions $state
        } catch {
            [IO.File]::WriteAllText((Get-DesktopStopFile $token), '')
            $state.Desktop = $null
            Stop-IdleServices $state
            throw
        }
        return
    }

    $stamp = Get-ProcessStamp $ready.runtime_pid
    if (-not $stamp) { throw 'Workbench service exited before the browser could open.' }
    $state.Web = @{pid=$ready.runtime_pid; stamp=$stamp}
    Save-Sessions $state
    try {
        Start-Process $taskUrl
    } catch {
        $state.Web = $null
        Stop-IdleServices $state
        Save-Sessions $state
        throw
    }
} finally {
    if ($taskLockHeld) { $taskLock.ReleaseMutex() }
    $taskLock.Dispose()
}
