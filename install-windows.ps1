# Install the open routine client without Cython or a private core package.
# Uses an installed PyTorch and never replaces it; pip installs PyTorch where it is missing. Never installs a driver.
# Local source is the default. A future release wheel requires both URL and hash.
[CmdletBinding()]
param(
    [string]$Python = "python",
    [string]$SourcePath = $PSScriptRoot,
    [string]$WheelUrl = $(if ($env:ARITHEIA_WHEEL_URL) { $env:ARITHEIA_WHEEL_URL } else { $env:COMPUTEPROOF_WHEEL_URL }),
    [string]$WheelSha256 = $(if ($env:ARITHEIA_WHEEL_SHA256) { $env:ARITHEIA_WHEEL_SHA256 } else { $env:COMPUTEPROOF_WHEEL_SHA256 }),
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA "Aritheia"),
    [string]$RunRoot = (Join-Path $HOME "aritheia-runs"),
    [switch]$Run
)
$ErrorActionPreference = "Stop"
if ($env:OS -ne "Windows_NT") { throw "This installer is for native Windows. Use install-linux.sh in WSL2." }

function Invoke-CheckedPython {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python command failed (exit $LASTEXITCODE)." }
}

$Python = (Get-Command $Python -ErrorAction Stop).Source
Invoke-CheckedPython $Python @("-c", "import sys,struct; assert sys.version_info >= (3,10) and struct.calcsize('P') == 8, '64-bit Python 3.10+ required'")

if ($WheelUrl) {
    if ($WheelUrl -notmatch '^https://') { throw "WheelUrl must use HTTPS." }
    if ($WheelSha256 -notmatch '^[0-9a-fA-F]{64}$') { throw "WheelSha256 must contain the published SHA-256." }
    $WheelName = [IO.Path]::GetFileName(([Uri]$WheelUrl).AbsolutePath)
    if ($WheelName -notmatch '^aritheia-[^/\\]+\.whl$') { throw "WheelUrl must end in the published aritheia-*.whl file name." }
} else {
    $SourcePath = (Resolve-Path $SourcePath).Path
    if (!(Test-Path (Join-Path $SourcePath "pyproject.toml")) -or
        !(Test-Path (Join-Path $SourcePath "src/agrel_public/exact.py"))) {
        throw "Select the complete source directory or provide a release wheel URL and SHA-256."
    }
}

New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
$Venv = Join-Path $InstallRoot "client-venv"
Invoke-CheckedPython $Python @("-m", "venv", "--system-site-packages", $Venv)
$ClientPython = Join-Path $Venv "Scripts/python.exe"
Invoke-CheckedPython $Python @((Join-Path $PSScriptRoot "scripts/reuse_environment.py"), $ClientPython)
$TempDirectory = $null
try {
    if ($WheelUrl) {
        $TempDirectory = Join-Path $InstallRoot ("download-" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $TempDirectory | Out-Null
        $Wheel = Join-Path $TempDirectory $WheelName  # pip needs the published file name (it carries the version)
        Invoke-WebRequest -Uri $WheelUrl -OutFile $Wheel -UseBasicParsing
        $ActualHash = (Get-FileHash -LiteralPath $Wheel -Algorithm SHA256).Hash
        if ($ActualHash -ne $WheelSha256) { throw "Wheel SHA-256 mismatch; refusing installation." }
        $InstallTarget = "${Wheel}"
    } else {
        $InstallTarget = "${SourcePath}"
    }
    Invoke-CheckedPython $ClientPython @("-m", "pip", "install", "--disable-pip-version-check", $InstallTarget)
    Invoke-CheckedPython $ClientPython @("-c", "import agrel_public; print('Aritheia', agrel_public.__version__)")
    & $ClientPython -m aritheia doctor
    if ($LASTEXITCODE -ne 0) { throw "Preflight is incomplete; inspect the doctor output before testing." }
    if ($Run) {
        New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
        $Output = Join-Path $RunRoot ("run-" + [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ"))
        # No automatic download/execution/upload consent for optional deep cases.
        Invoke-CheckedPython $ClientPython @("-m", "aritheia", "guided", "--all-devices", "--out", $Output)
    } else {
        Write-Host "Installed. Start testing with: & '$ClientPython' -m aritheia guided"
    }
} finally {
    if ($TempDirectory -and (Test-Path -LiteralPath $TempDirectory)) {
        Remove-Item -LiteralPath $TempDirectory -Recurse -Force
    }
}
