# Exercise the shared-service lifecycle with isolated launch and stop stubs.
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$cache = Get-Item -LiteralPath (Join-Path $root 'cache')
if ($cache.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked workspace cache' }
$fixture = Join-Path $cache.FullName ('workbench_test_' + [Guid]::NewGuid().ToString('N'))
$launchers = Join-Path $fixture 'deployment\launchers'
New-Item -ItemType Directory -Path $launchers -Force | Out-Null
$launcher = Join-Path $launchers 'workbench.ps1'
$sessionPath = Join-Path $fixture 'cache\launcher\workbench_sessions.json'
$openLog = Join-Path $fixture 'browser.log'
$stopLog = Join-Path $fixture 'stop.log'
$browserFailure = Join-Path $fixture 'fail-browser'

function Assert-Result($Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
}
function Read-Sessions {
    Get-Content -LiteralPath $sessionPath -Encoding UTF8 -Raw | ConvertFrom-Json
}
function Count-Stops {
    if (-not (Test-Path -LiteralPath $stopLog)) { return 0 }
    return @(Get-Content -LiteralPath $stopLog).Count
}
function Start-Process([string]$FilePath) {
    Assert-Result ($FilePath -eq 'http://127.0.0.1:5100/') 'Unexpected process start in fixture'
    if (Test-Path -LiteralPath $browserFailure) { throw 'Expected browser failure' }
    Add-Content -LiteralPath $openLog -Value 'opened'
}

try {
    Copy-Item -LiteralPath (Join-Path $root 'deployment\launchers\workbench.ps1') -Destination $launcher
    @'
param([switch]$NoBrowser,[switch]$PassThru)
if (!$NoBrowser -or !$PassThru) { throw 'Expected an internal service startup' }
[pscustomobject]@{service='kat-backend';runtime_pid=$PID}
exit 0
'@ | Set-Content -LiteralPath (Join-Path $launchers 'start_demo.ps1') -Encoding ASCII
    @'
param([switch]$PassThru,[string]$LauncherSession)
if (!$PassThru -or $LauncherSession -notmatch '^[0-9a-f]{32}$') { throw 'Expected a controlled desktop session' }
[pscustomobject]@{Id=$PID}
'@ | Set-Content -LiteralPath (Join-Path $launchers 'start_desktop.ps1') -Encoding ASCII
    @'
$base = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (Test-Path -LiteralPath (Join-Path $base 'fail-stop')) { throw 'Expected stop failure' }
Add-Content -LiteralPath (Join-Path $base 'stop.log') -Value 'stopped'
'@ | Set-Content -LiteralPath (Join-Path $launchers 'stop_demo.ps1') -Encoding ASCII

    & $launcher -Mode Web
    Assert-Result ((Read-Sessions).Web.pid -eq $PID) 'Web not registered'
    & $launcher -Mode Web -OpenOnly
    Assert-Result (@(Get-Content -LiteralPath $openLog).Count -eq 2) 'Explicit web open did not reopen page'
    & $launcher -Mode Desktop
    $token = (Read-Sessions).Desktop.token
    & $launcher -Mode Web -StopOnly
    & $launcher -Mode Web -StopOnly
    Assert-Result (-not (Read-Sessions).Web -and (Count-Stops) -eq 0) 'Web stop interrupted the desktop'
    Assert-Result (@(Get-Content -LiteralPath $openLog).Count -eq 2) 'Stopping an inactive web session reopened it'
    & $launcher -Mode Desktop
    $request = Join-Path (Split-Path $sessionPath) ('desktop-stop-' + $token)
    Assert-Result (Test-Path -LiteralPath $request) 'Desktop close request was not delivered'
    & $launcher -Mode Desktop -ReleaseDesktop ('0' * 32)
    Assert-Result ((Read-Sessions).Desktop.token -eq $token) 'Wrong token released the session'
    & $launcher -Mode Desktop -ReleaseDesktop $token
    Assert-Result (-not (Read-Sessions).Desktop -and (Count-Stops) -eq 1) 'Last desktop did not stop services'
    Assert-Result (-not (Test-Path -LiteralPath $request)) 'Close request survived release'

    & $launcher -Mode Desktop
    $token = (Read-Sessions).Desktop.token
    & $launcher -Mode Web -OpenOnly
    & $launcher -Mode Desktop -ReleaseDesktop $token
    Assert-Result ((Read-Sessions).Web -and (Count-Stops) -eq 1) 'Desktop close interrupted the web'

    $failure = Join-Path $fixture 'fail-stop'
    [IO.File]::WriteAllText($failure, '')
    $caught = $false
    try { & $launcher -Mode Web }
    catch {
        if ($_.Exception.Message -ne 'Expected stop failure') { throw }
        $caught = $true
    }
    Assert-Result ($caught -and (Read-Sessions).Web) 'Stop failure discarded the retryable session'
    Remove-Item -LiteralPath $failure
    & $launcher -Mode Web
    Assert-Result (-not (Read-Sessions).Web -and (Count-Stops) -eq 2) 'Web stop did not retry'

    & $launcher -Mode Web
    $stale = Read-Sessions
    $stale.Web.stamp = '0'
    [IO.File]::WriteAllText($sessionPath, (ConvertTo-Json -InputObject $stale))
    & $launcher -Mode Web
    Assert-Result ((Read-Sessions).Web.stamp -ne '0' -and (Count-Stops) -eq 2) 'Stale web marker was treated as live'
    & $launcher -Mode Web
    Assert-Result ((Count-Stops) -eq 3) 'Fresh web session could not be stopped'

    [IO.File]::WriteAllText($browserFailure, '')
    $caught = $false
    try { & $launcher -Mode Web }
    catch {
        if ($_.Exception.Message -ne 'Expected browser failure') { throw }
        $caught = $true
    }
    Assert-Result ($caught -and -not (Read-Sessions).Web -and (Count-Stops) -eq 4) 'Failed browser launch kept an unused session'
    Write-Output 'PASS web toggle, desktop close, shared services, scoped stop signals, stop retry and startup recovery'
} finally {
    $resolved = (Resolve-Path -LiteralPath $fixture).ProviderPath
    if (-not $resolved.StartsWith((Join-Path $cache.FullName 'workbench_test_'), [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Unexpected test output location'
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
