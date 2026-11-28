# Second experiment batch: global version-family cutoff (2025-09-25, V10x -> V11x)
# combined with the hero-level corrections.  Run after run_rework_experiments.ps1.

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path 'reports/bc_rework', 'runs/bc_rework' | Out-Null
$env:PYTHONPATH = 'src'
$py = '.venv_llm/Scripts/python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

$variants = @(
    @{ name = 'global';           games = 'data/processed/hero_reworks/games_global.parquet';                 weighted = $false },
    @{ name = 'global_strict_b';  games = 'data/processed/hero_reworks/games_global_strict_b.parquet';        weighted = $false },
    @{ name = 'global_hero_soft'; games = 'data/processed/hero_reworks/games_global_hero_soft_b.parquet';     weighted = $true  }
)

foreach ($v in $variants) {
    $out = "runs/bc_rework/$($v.name)"
    $report = "reports/bc_rework/$($v.name).json"
    Write-Host "[global-experiment] $($v.name) -> $report"
    $args = @('scripts/train_bc_kpl.py', '--games', $v.games, '--epochs', '200', '--threads', '2',
              '--out', $out, '--report', $report)
    if ($v.weighted) { $args += '--weighted' }
    & $py @args 2>&1 | Tee-Object -FilePath "reports/bc_rework/$($v.name).log" | Select-Object -Last 6
    if ($LASTEXITCODE -ne 0) { throw "training failed for $($v.name)" }
}
Write-Host '[global-experiment] all runs done'
