$ErrorActionPreference = 'Stop'
$desktop = [Environment]::GetFolderPath([Environment+SpecialFolder]::DesktopDirectory)
$shell = New-Object -ComObject WScript.Shell
$edge = Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'
$pageIcon = if (Test-Path -LiteralPath $edge) { "$edge,0" } else { "$env:SystemRoot\System32\shell32.dll,13" }

$entries = @(
    @{ Name = 'NoteFall - 调整键盘位置'; Target = 'start_position.cmd'; Icon = "$env:SystemRoot\System32\sti_ci.dll,0"; Description = 'Open the live Astra Pro view to position the keyboard.' }
    @{ Name = 'NoteFall - 打开演奏页面'; Target = 'start_game.cmd'; Icon = $pageIcon; Description = 'Open the NoteFall studio for free play, recording and the rhythm game.' }
)
foreach ($entry in $entries) {
    $target = (Get-Item -LiteralPath (Join-Path $PSScriptRoot $entry.Target)).FullName
    $path = Join-Path $desktop ($entry.Name + '.lnk')
    $shortcut = $shell.CreateShortcut($path)
    $shortcut.TargetPath = $target
    $shortcut.WorkingDirectory = $PSScriptRoot
    $shortcut.Arguments = ''
    $shortcut.Description = $entry.Description
    $shortcut.IconLocation = $entry.Icon
    $shortcut.WindowStyle = 7
    $shortcut.Save()
    Write-Output $path
}
