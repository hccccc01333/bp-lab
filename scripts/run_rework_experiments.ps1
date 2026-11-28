# Retrain the BC Agent on each rework-filtering variant and collect metrics.
# Run from the repository root:  powershell -File scripts/run_rework_experiments.ps1

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path 'reports/bc_rework', 'runs/bc_rework' | Out-Null
$env:PYTHONPATH = 'src'
$py = '.venv_llm/Scripts/python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

$variants = @(
    @{ name = 'baseline';    games = 'data/processed/games.parquet';                                    weighted = $false },
    @{ name = 'strict_b';    games = 'data/processed/hero_reworks/games_valid_tier_b.parquet';           weighted = $false },
    @{ name = 'hero_b';      games = 'data/processed/hero_reworks/games_hero_b.parquet';                 weighted = $false },
    @{ name = 'soft_b';      games = 'data/processed/hero_reworks/games_soft_b.parquet';                 weighted = $true  },
    @{ name = 'hero_soft_b'; games = 'data/processed/hero_reworks/games_hero_soft_b.parquet';            weighted = $true  }
)

foreach ($v in $variants) {
    $out = "runs/bc_rework/$($v.name)"
    $report = "reports/bc_rework/$($v.name).json"
    Write-Host "[experiment] $($v.name) -> $report"
    $args = @(
        'scripts/train_bc_kpl.py',
        '--games', $v.games,
        '--epochs', '200',
        '--threads', '2',
        '--out', $out,
        '--report', $report
    )
    if ($v.weighted) { $args += '--weighted' }
    & $py @args 2>&1 | Tee-Object -FilePath "reports/bc_rework/$($v.name).log" | Select-Object -Last 6
    if ($LASTEXITCODE -ne 0) { throw "training failed for $($v.name)" }
}
Write-Host '[experiment] all runs done'
