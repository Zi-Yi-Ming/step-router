param()

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $root ".env"
$examplePath = Join-Path $root ".env.example"

if (Test-Path $envPath) {
    $content = [System.IO.File]::ReadAllText($envPath)
} else {
    $content = [System.IO.File]::ReadAllText($examplePath)
}

$secureKey = Read-Host "Step Plan API Key" -AsSecureString
$key = [System.Net.NetworkCredential]::new("", $secureKey).Password
if ([string]::IsNullOrWhiteSpace($key)) {
    throw "API Key cannot be empty."
}

$pattern = "(?m)^STEP_PLAN_API_KEY=.*$"
$replacement = [System.Text.RegularExpressions.MatchEvaluator] { param($match) "STEP_PLAN_API_KEY=$key" }
if ([regex]::IsMatch($content, $pattern)) {
    $content = [regex]::Replace($content, $pattern, $replacement)
} else {
    $content = $content.TrimEnd() + "`nSTEP_PLAN_API_KEY=$key`n"
}

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[System.IO.File]::WriteAllText($envPath, $content, $utf8NoBom)
$present = [regex]::IsMatch([System.IO.File]::ReadAllText($envPath), "(?m)^STEP_PLAN_API_KEY=\S+$")
Write-Output "STEP_PLAN_API_KEY saved to .env: $present"
