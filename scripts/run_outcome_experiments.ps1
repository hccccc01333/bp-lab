# Same 8 rework/version variants, evaluated on the outcome (win-probability) model.
# Metrics are copied to reports/outcome_rework/<name>.json after each run.

# Native commands write sklearn/LightGBM warnings to stderr, which PowerShell 5.1
# turns into NativeCommandError under 'Stop'.  Rely on $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force -Path 'reports/outcome_rework' | Out-Null
$env:PYTHONPATH = 'src'
$py = '.venv_llm/Scripts/python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

$variants = @(
    @{ name = 'baseline';         games = 'data/processed/games.parquet';                                         weighted = $false },
    @{ name = 'strict_b';         games = 'data/processed/hero_reworks/games_valid_tier_b.parquet';                weighted = $false },
    @{ name = 'hero_b';           games = 'data/processed/hero_reworks/games_hero_b.parquet';                      weighted = $false },
    @{ name = 'soft_b';           games = 'data/processed/hero_reworks/games_soft_b.parquet';                      weighted = $true  },
    @{ name = 'hero_soft_b';      games = 'data/processed/hero_reworks/games_hero_soft_b.parquet';                 weighted = $true  },
    @{ name = 'global';           games = 'data/processed/hero_reworks/games_global.parquet';                      weighted = $false },
    @{ name = 'global_strict_b';  games = 'data/processed/hero_reworks/games_global_strict_b.parquet';             weighted = $false },
    @{ name = 'global_hero_soft'; games = 'data/processed/hero_reworks/games_global_hero_soft_b.parquet';          weighted = $true  }
)

foreach ($v in $variants) {
    Write-Host "[outcome-experiment] $($v.name)"
    $args = @('scripts/train_outcome.py', '--data', $v.games)
    if ($v.weighted) { $args += '--weighted' }
    & $py @args 2>&1 | Tee-Object -FilePath "reports/outcome_rework/$($v.name).log" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "outcome training failed for $($v.name)" }
    Copy-Item -Force 'reports/outcome_metrics.json' "reports/outcome_rework/$($v.name).json"
    Copy-Item -Force 'reports/outcome_metrics.csv' "reports/outcome_rework/$($v.name)_metrics.csv"
}
Write-Host '[outcome-experiment] all runs done'
