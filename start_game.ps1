param([switch]$InspectBrowser, [switch]$Position)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$runtime = Join-Path $PSScriptRoot 'outputs\local'
$positionRequest = Join-Path $runtime 'game\position.request'
$positionTitle = 'NoteFall | Astra Pro live alignment'
$desktopShell = New-Object -ComObject WScript.Shell
Add-Type -Name Windows -Namespace NoteFall -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll", CharSet=System.Runtime.InteropServices.CharSet.Unicode)]
public static extern System.IntPtr FindWindow(System.IntPtr className, string title);
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool SetForegroundWindow(System.IntPtr window);
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool IsIconic(System.IntPtr window);
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool ShowWindowAsync(System.IntPtr window, int command);
'@

function Show-Window($handle, $title) {
    if ([NoteFall.Windows]::IsIconic($handle)) { [void][NoteFall.Windows]::ShowWindowAsync($handle, 9) }
    if (![NoteFall.Windows]::SetForegroundWindow($handle)) { [void]$desktopShell.AppActivate($title) }
}

function Get-GameWindow {
    $profilePath = Join-Path $runtime 'game-browser'
    foreach ($window in Get-Process -Name msedge,chrome -ErrorAction SilentlyContinue) {
        if ($window.MainWindowTitle -notlike '*NoteFall*') { continue }
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($window.Id)"
        if ($process.CommandLine -and $process.CommandLine.IndexOf($profilePath,[StringComparison]::OrdinalIgnoreCase) -ge 0) {
            return $window
        }
    }
}

function Wait-ForGameWindow {
    $deadline = [DateTime]::UtcNow.AddSeconds(6)
    do {
        $window = Get-GameWindow
        if ($window) { Show-Window $window.MainWindowHandle $window.MainWindowTitle; return }
        Start-Sleep -Milliseconds 180
    } while ([DateTime]::UtcNow -lt $deadline)
}

function Wait-ForPositionWindow($child) {
    $deadline = [DateTime]::UtcNow.AddSeconds(18)
    do {
        $handle = [NoteFall.Windows]::FindWindow([IntPtr]::Zero, $positionTitle)
        if ($handle -ne [IntPtr]::Zero) { Show-Window $handle $positionTitle; return }
        if ($child -and $child.HasExited) { break }
        Start-Sleep -Milliseconds 120
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "The positioning window could not open. See the launcher logs in $runtime."
}

function Start-WindowHost($module, $logName, $extraArgs) {
    [void][IO.Directory]::CreateDirectory($runtime)
    $pythonWindow = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
    Start-Process -FilePath $pythonWindow -ArgumentList (@('-m', $module) + $extraArgs) -WorkingDirectory $PSScriptRoot -PassThru `
        -RedirectStandardOutput (Join-Path $runtime "$logName.stdout.log") -RedirectStandardError (Join-Path $runtime "$logName.stderr.log")
}

function Get-GameHealth {
    $portFile = Join-Path $runtime 'game\ui-port.txt'
    $ports = @(5184)
    $savedPort = 0
    if ([IO.File]::Exists($portFile) -and
        [int]::TryParse([IO.File]::ReadAllText($portFile), [ref]$savedPort) -and
        $savedPort -gt 0 -and $savedPort -le 65535 -and $savedPort -ne 5184) {
        $ports = @($savedPort, 5184)
    }
    foreach ($port in $ports) {
        try {
            $reply = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/health" -TimeoutSec 1
            if ($reply.app -eq 'notefall-depth-game') {
                $reply | Add-Member -NotePropertyName listenPort -NotePropertyValue $port -Force
                return $reply
            }
        } catch { }
    }
}

# Both desktop shortcuts serialize device handoff, including rapid double clicks.
$mutex = [Threading.Mutex]::new($false, 'Local\NoteFallDepthDesktopLaunch5184')
$locked = $false
try {
    try { $locked = $mutex.WaitOne() } catch [Threading.AbandonedMutexException] { $locked = $true }
    $health = Get-GameHealth
    if ($health.app -eq 'notefall-depth-game') {
        if ($Position) {
            if (!$health.positioning) { throw 'The running game predates the positioning shortcut. Close its camera window once and try again.' }
            [void][IO.Directory]::CreateDirectory((Split-Path $positionRequest))
            [IO.File]::WriteAllText($positionRequest, '')
            Wait-ForPositionWindow $null
            exit 0
        }
        if (Test-Path -LiteralPath $positionRequest) { Remove-Item -LiteralPath $positionRequest -Force }
        $openGameRequest = Join-Path $runtime 'game\open-game.request'
        [void][IO.Directory]::CreateDirectory((Split-Path $openGameRequest))
        $openGameAck = Join-Path $runtime 'game\open-game.ack'
        $previous = if ([IO.File]::Exists($openGameRequest)) { [IO.File]::ReadAllText($openGameRequest).Trim() }
        $acked = if ([IO.File]::Exists($openGameAck)) { [IO.File]::ReadAllText($openGameAck).Trim() }
        if (!$previous -or $previous -eq $acked) {
            $pending = "$openGameRequest.tmp"
            [IO.File]::WriteAllText($pending, [Guid]::NewGuid().ToString())
            if ([IO.File]::Exists($openGameRequest)) {
                [IO.File]::Replace($pending, $openGameRequest, [NullString]::Value)
            } else {
                [IO.File]::Move($pending, $openGameRequest)
            }
        }
        $browserWindow = Get-GameWindow
        if ($browserWindow) {
            Show-Window $browserWindow.MainWindowHandle $browserWindow.MainWindowTitle
            exit 0
        }
        & $python -m mlpiano.game --page-only --server-port $health.listenPort
        if ($LASTEXITCODE -ne 0) { throw 'The game page could not open.' }
        Wait-ForGameWindow
        exit 0
    }
    if (!(Test-Path -LiteralPath $python)) {
        & .\setup.cmd
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $python -c "from importlib.util import find_spec; import sys; sys.exit(0 if find_spec('websockets') else 1)"
    if ($LASTEXITCODE -ne 0) {
        & .\setup.cmd
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if (!$Position) {
        $build = Get-Item -LiteralPath 'frontend/dist/index.html' -ErrorAction SilentlyContinue
        $samples = @(Get-ChildItem -Path 'frontend/public/samples/salamander-v3-close/*.ogg' -ErrorAction SilentlyContinue)
        if ($samples.Count -ne 480) {
            Write-Host 'Preparing the original studio piano for local playback and export...'
            & $python frontend/scripts/fetch-studio-piano.py
            if ($LASTEXITCODE -ne 0) {
                Write-Warning 'Could not install all piano samples. Live synthesized sound is available. Reopen the launcher with internet access to finish the sample installation.'
            }
        }
        $newerSource = $false
        if ($build) {
            $newerSource = Get-ChildItem -Path 'frontend/src','frontend/public','frontend/package-lock.json','frontend/index.html','frontend/vite.config.ts' -Recurse -File |
                Where-Object { $_.LastWriteTimeUtc -gt $build.LastWriteTimeUtc } | Select-Object -First 1
        }
        if (!$build -or $newerSource) {
            Push-Location -LiteralPath 'frontend'
            try {
                $installed = Get-Item -LiteralPath 'node_modules/.package-lock.json' -ErrorAction SilentlyContinue
                if (!$installed -or $installed.LastWriteTimeUtc -lt (Get-Item package-lock.json).LastWriteTimeUtc) {
                    & npm.cmd ci --no-audit --no-fund
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                }
                & npm.cmd run build
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            } finally { Pop-Location }
        }
    }

    # Only hand off this checkout's idle viewer. A labelled recording has a separate lifecycle.
    $viewers = @{
        'NoteFall | Visible white keys' = 'outputs/local/wide/status.json'
        'NoteFall | Five-finger depth experiment' = 'outputs/local/trial/status.json'
    }
    foreach ($proc in Get-Process -Name python,pythonw -ErrorAction SilentlyContinue) {
        $isPositionViewer = $proc.MainWindowTitle -eq $positionTitle
        $statusFile = $viewers[$proc.MainWindowTitle]
        if (!$isPositionViewer -and (!$statusFile -or !(Test-Path -LiteralPath $statusFile))) { continue }
        $record = Get-CimInstance Win32_Process -Filter "ProcessId = $($proc.Id)"
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId = $($record.ParentProcessId)"
        $venvPath = (Join-Path $PSScriptRoot '.venv\Scripts') + '\'
        $isOurs = @($record.ExecutablePath, $parent.ExecutablePath) | Where-Object {
            $_ -and $_.StartsWith($venvPath, [StringComparison]::OrdinalIgnoreCase)
        }
        if (!$isOurs) { continue }
        if ($isPositionViewer -and $record.CommandLine -match '-m\s+mlpiano\.preview\b') {
            if ($Position) { Show-Window $proc.MainWindowHandle $positionTitle; exit 0 }
            [IO.File]::WriteAllText((Join-Path $runtime 'alignment_preview\handoff.request'), '')
            if (!$proc.WaitForExit(9000)) { throw 'The positioning window has not released the Astra Pro.' }
            continue
        }
        if ($record.CommandLine -notmatch '-m\s+mlpiano\.(wide_trial|trial)\b') { continue }
        $status = Get-Content -LiteralPath $statusFile -Raw | ConvertFrom-Json
        if ($status.state -ne 'live_preview') {
            throw "The camera viewer is busy ($($status.state)). Finish its current operation before starting the game."
        }
        [void]$proc.CloseMainWindow()
        if (!$proc.WaitForExit(6000)) { throw 'The camera viewer has not released the Astra Pro.' }
    }
    if ($Position) {
        $child = Start-WindowHost 'mlpiano.preview' 'position-launch' @()
        Wait-ForPositionWindow $child
        exit 0
    }
    if (Test-Path -LiteralPath $positionRequest) { Remove-Item -LiteralPath $positionRequest -Force }
    $extra = @()
    if ($InspectBrowser) { $extra += '--inspect-browser' }
    $child = Start-WindowHost 'mlpiano.game' 'game-launcher' $extra
    $deadline = [DateTime]::UtcNow.AddSeconds(20)
    do {
        $health = Get-GameHealth
        if ($health.app -eq 'notefall-depth-game') { Wait-ForGameWindow; exit 0 }
        Start-Sleep -Milliseconds 150
    } while (!$child.HasExited -and [DateTime]::UtcNow -lt $deadline)
    throw "The game could not start. See $runtime\game-launcher.stderr.log."
} catch {
    [void]$desktopShell.Popup($_.Exception.Message, 0, 'NoteFall', 16)
    exit 1
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
