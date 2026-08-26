# ============================================================
#  tree.ps1 - Fast directory tree with exclusions + limits
#  Fully excluded : .claude __pycache__ .venv .git node_modules
#  Limited (first 2 files only) : Twitter15 Twitter16
#  Usage (in PowerShell):
#       .\tree.ps1                 # current folder
#       .\tree.ps1 "D:\myProject"  # given folder
#  Output saved to tree.txt (UTF-8)
# ============================================================

param(
    [string]$Root = (Get-Location).Path
)

$Exclude  = @('.claude','__pycache__','.venv','.git','node_modules')
$Limited  = @('Twitter15','Twitter16')
$MaxFiles = 2
$OutFile  = 'tree.txt'

$sb = New-Object System.Text.StringBuilder

function Walk($path, $prefix) {
    $name = Split-Path $path -Leaf
    $isLimited = $Limited -contains $name

    # --- Files ---
    if ($isLimited) {
        $files = Get-ChildItem -LiteralPath $path -File -ErrorAction SilentlyContinue |
                 Select-Object -First $MaxFiles          # stops early = fast
        foreach ($f in $files) {
            [void]$sb.AppendLine("$prefix|-- $($f.Name)")
        }
        [void]$sb.AppendLine("$prefix|-- ... (more files hidden)")
    }
    else {
        Get-ChildItem -LiteralPath $path -File -ErrorAction SilentlyContinue |
        ForEach-Object { [void]$sb.AppendLine("$prefix|-- $($_.Name)") }
    }

    # --- Subfolders ---
    Get-ChildItem -LiteralPath $path -Directory -ErrorAction SilentlyContinue |
    Where-Object { $Exclude -notcontains $_.Name } |
    ForEach-Object {
        [void]$sb.AppendLine("$prefix+-- [$($_.Name)]")
        Walk $_.FullName "$prefix    "
    }
}

[void]$sb.AppendLine($Root)
Walk $Root ""

$sb.ToString() | Set-Content -Path $OutFile -Encoding UTF8
Write-Host $sb.ToString()
Write-Host "`nTree saved to $OutFile"