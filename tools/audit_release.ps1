param(
    [string]$Root = "."
)

$ErrorActionPreference = "Stop"
$resolved = (Resolve-Path -LiteralPath $Root).Path
$excluded = @(
    "docs/privacy.md",
    "tools/audit_release.ps1"
)

$textPatterns = @(
    "C:\\Users\\[^\\/\s]+",
    "/(?:home|home2|root|mnt)/[^/\s]+",
    "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "(?:10\.|192\.168\.|172\.(?:1[6-9]|2[0-9]|3[01])\.)(?:\d{1,3}\.){1,2}\d{1,3}",
    "(?:ghp_|github_pat_|sk-|AKIA|ASIA|xox[baprs]-|AIza)[A-Za-z0-9_-]{12,}",
    "BEGIN [A-Z ]+ PRIVATE KEY",
    "(password|passwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*[^\s]+"
) -join "|"

$rgCmd = Get-Command rg -ErrorAction SilentlyContinue
if ($null -ne $rgCmd) {
    $hits = & rg -l -i --hidden --no-ignore --text --glob "!.git/**" $textPatterns $resolved
    if ($LASTEXITCODE -notin 0, 1) {
        throw "ripgrep failed during the release audit"
    }
    $relativeHits = @($hits | ForEach-Object {
        $_.Substring($resolved.Length).TrimStart("\", "/").Replace("\", "/")
    } | Where-Object { $_ -notin $excluded })
} else {
    $regex = [System.Text.RegularExpressions.Regex]::new(
        $textPatterns,
        [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
    )
    $relativeHits = @(Get-ChildItem -LiteralPath $resolved -Recurse -File -Force |
        ForEach-Object {
            $rel = $_.FullName.Substring($resolved.Length).TrimStart("\", "/").Replace("\", "/")
            if ($rel -like ".git/*" -or $rel -in $excluded) {
                return
            }
            $content = [System.IO.File]::ReadAllText($_.FullName)
            if ($regex.IsMatch($content)) {
                $rel
            }
        })
}

$blockedExtensions = @(
    ".doc", ".docx", ".pdf", ".pt", ".pth", ".ckpt", ".safetensors",
    ".tar", ".gz", ".tgz", ".zip", ".7z", ".rar", ".bin", ".pkl",
    ".pickle", ".joblib", ".onnx", ".h5", ".hdf5", ".npy", ".npz",
    ".csv", ".jsonl", ".log", ".sqlite", ".db"
)
$binaryHits = @(Get-ChildItem -LiteralPath $resolved -Recurse -File -Force |
    Where-Object { $_.Extension.ToLowerInvariant() -in $blockedExtensions } |
    ForEach-Object {
        $_.FullName.Substring($resolved.Length).TrimStart("\", "/")
    })

$blockedDirectoryNames = @(
    ".git", ".ruff_cache", ".pytest_cache", "__pycache__", "build", "dist"
)
$directoryHits = @(Get-ChildItem -LiteralPath $resolved -Recurse -Directory -Force |
    Where-Object {
        $_.Name -in $blockedDirectoryNames -or $_.Name -like "*.egg-info"
    } |
    ForEach-Object {
        $_.FullName.Substring($resolved.Length).TrimStart("\", "/")
    })

$linkHits = @(Get-ChildItem -LiteralPath $resolved -Recurse -Force |
    Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } |
    ForEach-Object {
        $_.FullName.Substring($resolved.Length).TrimStart("\", "/")
    })

if (
    $relativeHits.Count -gt 0 -or
    $binaryHits.Count -gt 0 -or
    $directoryHits.Count -gt 0 -or
    $linkHits.Count -gt 0
) {
    Write-Error "Release audit failed. Review the listed files."
    $relativeHits | Sort-Object -Unique
    $binaryHits | Sort-Object -Unique
    $directoryHits | Sort-Object -Unique
    $linkHits | Sort-Object -Unique
    exit 1
}

Write-Output "Release audit passed: no blocked path, secret, cache, link, or binary pattern found."
