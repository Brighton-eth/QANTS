# Sawego Quant

Système de trading quantitatif intraday (crypto Binance, forex Dukascopy). Spécification : `PRD.md`.
Règles pour Claude Code : `CLAUDE.md`.

## Installation

```bash
uv sync
uv run quant --help
uv run quant config check      # valide config/*.yaml
```

## Données (phase 1)

```bash
uv run quant data binance                  # archives data.binance.vision : barres + funding
uv run quant data binance --source api --no-funding   # secours : API data-api.binance.vision (barres seules)
uv run quant data binance --venue binance_um --no-funding   # perpétuels USDⓈ-M 1 min -> <SYMBOL>_um_1m.parquet
uv run quant data dukascopy                # forex : plusieurs heures, débit limité, reprise automatique
uv run quant data update                   # chaque jour : ajoute les journées manquantes jusqu'à hier, puis qa
uv run quant qa                            # -> data/reports/quality.json
uv run quant explore                       # -> data/reports/explore.json
uv run quant regimes                       # -> data/reports/regimes.json
uv run quant console build                 # -> console/index.html (Avancement, prix, qualité)
uv run quant features build ETHUSDT       # features causales (cache data/features/<hash>/)
uv run quant costs show                    # coût aller-retour par venue (config/costs.yaml)
uv run quant costs estimate                # demi-spread estimé sur les barres -> data/reports/costs.json
```

Les fichiers déjà téléchargés (`data/raw/`) ne sont jamais retéléchargés.

Stockage : `data/bars/venue=…/instrument=…/month=YYYY-MM/data.parquet` et
`data/funding/instrument=…/data.parquet`. Un mois n'est réécrit que si son contenu change.
Anciens fichiers à plat de la phase 1 (`data/parquet/`) : `uv run quant data migrate`, une fois.

```bash
uv run quant data query "SELECT instrument, venue, count(*) FROM bars GROUP BY ALL"
```

Lire les données sans lecteur Parquet : export CSV pour Excel (séparateur « ; », virgule
décimale), dans `data/exports/`.

```bash
uv run quant data export BTCUSDT --start 2026-12-15                         # une journée, 1 min
uv run quant data export ETHUSDT --start 2026-11-01 --end 2026-11-30 --freq 1h
```

La console (`console/index.html`, à ouvrir dans un navigateur) montre l'avancement du plan de
livraison, lu dans `PRD.md` et l'historique git, et le prix et le volume de chaque instrument.

## Qualité

```bash
uv run pytest                  # tous les tests
uv run pytest tests/causalite  # tests de perturbation du futur
uv run ruff check . && uv run ruff format --check . && uv run mypy src
```

## Structure

| Dossier | Module du PRD | État |
| --- | --- | --- |
| `config/` | instruments, coûts, risque (Pydantic) | fait (T-0.4) ; coûts calibrés (T-1.5) |
| `src/quant/data/` | M1 ingestion | Binance (archive + API), Dukascopy |
| `src/quant/quality/` | M2 contrôle qualité | fait |
| `src/quant/regimes/` | M4 HMM, filtrage forward | fait ; walk-forward en T-2.4 |
| `src/quant/lab/` | M5 laboratoire | aperçu exploratoire seulement |
| `src/quant/reports/` | M10 console | fait |
| `src/quant/features/` | M3 features causales | fait (T-2.1, T-2.2) : `quant features list|build` |
| `labels/`, `backtest/`, `combine/`, `risk/`, `execution/`, `ops/` | M3, M6 à M9, M11 | vides : EPIC-2 et suivants |
