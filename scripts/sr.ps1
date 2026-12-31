# Step Router launcher wrapper for PowerShell. Run scripts/install_sr.ps1 to
# place `sr` on PATH; this script never modifies PATH or the PowerShell profile.
$srScript = Join-Path $PSScriptRoot "sr.py"
if (-not (Test-Path -LiteralPath $srScript)) {
    [Console]::Error.WriteLine("sr: launcher script not found: $srScript")
    exit 1
}

$exe = $null
$prefixArgs = @()
if ($env:STEP_ROUTER_PYTHON) {
    $candidate = $env:STEP_ROUTER_PYTHON.Trim().Trim('"')
    if ($candidate) {
        if (Test-Path -LiteralPath $candidate) {
            $exe = $candidate
        } else {
            $found = Get-Command $candidate -ErrorAction SilentlyContinue
            if ($found) { $exe = $found.Source }
        }
        if (-not $exe) {
            [Console]::Error.WriteLine("sr: STEP_ROUTER_PYTHON not found: $candidate")
            exit 1
        }
    }
}
if (-not $exe) {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            & $pyLauncher.Source -3.12 --version 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                $exe = $pyLauncher.Source
                $prefixArgs = @('-3.12')
            }
        } catch {
        }
    }
}
if (-not $exe) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) { $exe = $python.Source }
}
if (-not $exe) {
    [Console]::Error.WriteLine("sr: Python 3.12 was not found; install Python or set STEP_ROUTER_PYTHON.")
    exit 1
}

& $exe @prefixArgs $srScript @args
if ($null -eq $LASTEXITCODE) { exit 1 }
exit $LASTEXITCODE
