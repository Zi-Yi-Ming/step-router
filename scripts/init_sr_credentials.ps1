param(
    [string]$ProductHome
)

# Store the Step Plan API key in the Step Router product directory
# (%LOCALAPPDATA%\StepRouter\.env by default, or STEP_ROUTER_HOME\.env).
# This file is read by the `sr` launcher only; the key is never written into
# Step Code configuration, command arguments, logs, or the Step Code CLI
# child-process environment.

$ErrorActionPreference = "Stop"

function Resolve-ProductHome {
    param([string]$Explicit)
    $candidate = $null
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        $candidate = $Explicit.Trim()
    } elseif (-not [string]::IsNullOrWhiteSpace($env:STEP_ROUTER_HOME)) {
        $candidate = $env:STEP_ROUTER_HOME.Trim()
    } else {
        $local = $env:LOCALAPPDATA
        if ([string]::IsNullOrWhiteSpace($local)) {
            $local = [Environment]::GetFolderPath('LocalApplicationData')
        }
        if (-not [string]::IsNullOrWhiteSpace($local)) {
            $candidate = Join-Path $local 'StepRouter'
        }
    }
    if ([string]::IsNullOrWhiteSpace($candidate)) {
        throw "Cannot resolve the Step Router product directory. Pass -ProductHome or set STEP_ROUTER_HOME."
    }
    $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($candidate)
    return [System.IO.Path]::GetFullPath($resolved)
}

$homePath = Resolve-ProductHome -Explicit $ProductHome
$envPath = Join-Path $homePath ".env"

$secureKey = Read-Host "Step Plan API Key" -AsSecureString
$key = [System.Net.NetworkCredential]::new("", $secureKey).Password
if ([string]::IsNullOrWhiteSpace($key)) {
    throw "API Key cannot be empty."
}
$key = $key.Trim()
if ($key -match '[\s\x00-\x1f"'']') {
    throw "API Key must not contain whitespace, control characters, or quotes."
}

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
if (Test-Path -LiteralPath $envPath) {
    $existing = [System.IO.File]::ReadAllText($envPath)
} else {
    $existing = "# Step Router product credentials. Read by the sr launcher only.`n"
}
$eol = "`n"
if ($existing.Contains("`r`n")) { $eol = "`r`n" }
$normalized = $existing.Replace("`r`n", "`n").Replace("`r", "`n")
$lines = $normalized.Split("`n")
$output = New-Object System.Collections.Generic.List[string]
$replaced = $false
foreach ($line in $lines) {
    if ($line -match '^\s*STEP_PLAN_API_KEY\s*=') {
        if (-not $replaced) {
            $output.Add("STEP_PLAN_API_KEY=$key")
            $replaced = $true
        }
    } else {
        $output.Add($line)
    }
}
if (-not $replaced) {
    while ($output.Count -gt 0 -and $output[$output.Count - 1] -eq "") {
        $output.RemoveAt($output.Count - 1)
    }
    $output.Add("STEP_PLAN_API_KEY=$key")
    $output.Add("")
}
$content = ($output -join $eol)
if (-not $content.EndsWith($eol)) { $content += $eol }

New-Item -ItemType Directory -Path $homePath -Force | Out-Null
$tmp = Join-Path $homePath (".env." + [guid]::NewGuid().ToString("N") + ".tmp")
try {
    [System.IO.File]::WriteAllText($tmp, $content, $utf8NoBom)
    if (Test-Path -LiteralPath $envPath) {
        [System.IO.File]::Replace($tmp, $envPath, [System.Management.Automation.Language.NullString]::Value)
    } else {
        [System.IO.File]::Move($tmp, $envPath)
    }
} finally {
    if (Test-Path -LiteralPath $tmp) {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    }
}
Write-Output "STEP_PLAN_API_KEY saved to $envPath"
