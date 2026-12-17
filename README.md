# Sawego Quant

Système de trading quantitatif intraday (crypto Binance, forex HistData). Spécification : `PRD.md`.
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
uv run quant data metrics                 # positionnement des perpétuels toutes les 5 min (long/court, intérêt ouvert)
uv run quant data binance --venue binance_um --no-funding   # perpétuels USDⓈ-M 1 min -> <SYMBOL>_um_1m.parquet
uv run quant data histdata                 # forex : importe les ZIP HistData de data/raw/histdata/
uv run quant data update                   # chaque jour : ajoute les journées manquantes jusqu'à hier, puis qa
uv run quant qa                            # -> data/reports/quality.json
uv run quant explore                       # -> data/reports/explore.json
uv run quant regimes                       # -> data/reports/regimes.json
uv run quant console build                 # -> console/index.html (Avancement, prix, qualité)
uv run quant features build ETHUSDT       # features causales (cache data/features/<hash>/)
uv run quant costs show                    # coût aller-retour par venue (config/costs.yaml)
uv run quant costs estimate                # demi-spread estimé sur les barres -> data/reports/costs.json
uv run quant lab ic H-002 --feature ret_z:h=240   # IC Spearman par horizon, régime et pli walk-forward (hors bloc final)
uv run quant lab backtest H-002 --feature ret_z:h=60 --hold 60   # backtest net de coûts, walk-forward, inscrit au registre
uv run quant lab backtest H-003 --feature funding:days=30 --colonne z --seuil 2 --hold 480 --cote long   # colonne de la feature, un seul côté
uv run quant lab backtest H-006 --feature crowd --colonne ls_z --seuil 2 --hold 480 --ordres limite   # ordres limites (maker), sorties au marché si non remplies
uv run quant combine signals                 # registre des signaux (promus, candidats)
uv run quant combine run H-008              # ridge walk-forward sur les signaux du registre, puis backtest
uv run quant risk simulate H-006            # ciblage de volatilité, limites et paliers de perte sur le backtest
uv run quant lab verdict H-002              # verdict (DSR, trades, Sharpe net) + pré-filtre IC ; page Labo de la console
uv run quant lab folds BTCUSDT             # plis walk-forward purgés (purge + embargo)
uv run quant lab final H-002 --feature ret_z:h=240 --confirm   # bloc final : UNE lecture par signal, journalisée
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

## Forex (HistData, sans compte)

Dukascopy refuse les téléchargements automatisés. Le forex vient des fichiers gratuits de
HistData.com, téléchargés à la main (aucun compte, aucun pays exclu) :

1. Sur histdata.com, rubrique « Download Free Forex Data », choisir **ASCII**, puis
   **1 Minute Bar Quotes**, puis la paire (EUR/USD, GBP/USD, USD/JPY).
2. Télécharger un ZIP par année (2022 à 2025) et un par mois pour 2026.
3. Déposer les ZIP tels quels dans `data/raw/histdata/` (sous-dossiers acceptés).
4. `uv run quant data histdata`, puis `uv run quant qa`. La commande dit quels mois manquent.

Prix BID, heure de New York fixe (UTC−5) convertie en UTC ; volume non fourni (toujours 0).
Relancer après avoir ajouté un mois ne réécrit que les mois modifiés.

### Option : OANDA (compte démo)

Pour qui peut ouvrir un compte démo OANDA (refusé depuis certains pays, dont le Cameroun).
Mettre `venue: oanda` aux paires forex dans `config/instruments.yaml`, puis :

1. Ouvrir un compte démo sur oanda.com, puis se connecter au HUB (hub.oanda.com).
2. Menu **Outils** (Tools) > **API** > **Générer** (Generate), copier la clé affichée.
3. À la racine du dépôt, créer un fichier `.env` contenant une seule ligne :
   `OANDA_API_TOKEN=la-cle-copiee`. Ce fichier est ignoré par git : la clé ne quitte pas le PC.
4. `uv run quant data oanda --check`, puis `uv run quant data oanda` et `uv run quant qa`.

Une requête par jour et par paire, mise en cache dans `data/raw/oanda/` : la commande peut être
interrompue et relancée. Prix stocké : milieu (mid) ; colonne `spread` = ask − bid à la clôture.

## Paper trading (compte démo Binance)

Le paper trading passe par le **compte démo** des perpétuels Binance (`demo-fapi.binance.com`),
avec de faux fonds. Aucun chemin du code n'atteint le marché réel.

1. Sur binance.com, ouvrez **Demo Trading** (Futures) puis créez une clé API de démo.
2. Ajoutez-la dans le fichier `.env` à la racine du dépôt, sur votre machine uniquement
   (le fichier est ignoré par git ; ne la collez jamais dans une conversation) :

```
BINANCE_DEMO_API_KEY=...
BINANCE_DEMO_API_SECRET=...
```

Avant de lancer : `uv run quant data update` puis `uv run quant data metrics` (30 jours
d'historique du signal de foule), puis :

```
uv run quant paper replay --start 2024-03-01 --end 2024-03-31   # rejeu hors ligne (simulateur)
uv run quant paper run --courtier sim --minutes 60              # flux réel, ordres simulés
uv run quant paper run --courtier demo                           # flux réel, compte démo
```

Le journal de chaque journée est écrit dans `data/paper/AAAA-MM-JJ.jsonl`.

Chaque ordre passe par la couche de risque (`src/quant/risk/`) ; le coupe-circuit ferme tout
si les données ou la connexion manquent, ou si une exécution s'écarte de plus de 0,5 %.

Chaque minute, les exécutions du compte sont remontées et les positions attendues sont
rapprochées des positions du compte : deux écarts de suite déclenchent le coupe-circuit.
Au démarrage, les positions laissées par une session précédente sont fermées.

```
uv run quant paper report --jour 2026-12-17   # défaut : hier (UTC)
```

Le rapport (`data/reports/paper/AAAA-MM-JJ.json`) donne, par exécution et en moyenne : le
glissement (pb, positif = coût), le markout à +1, +5 et +30 min (pb, positif = favorable),
l'implementation shortfall par décision (exécuté et total, part non exécutée comprise), les
frais, la part maker, les entrées abandonnées et les écarts de rapprochement.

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
| `src/quant/data/` | M1 ingestion | Binance (archive + API), HistData (forex), OANDA (option), Dukascopy (bloqué) |
| `src/quant/quality/` | M2 contrôle qualité | fait |
| `src/quant/regimes/` | M4 HMM, filtrage forward | fait ; walk-forward en T-2.4 |
| `src/quant/lab/` | M5 laboratoire | journal, essais, IC par horizon et régime, bloc final verrouillé |
| `src/quant/reports/` | M10 console | fait |
| `src/quant/features/` | M3 features causales | fait (T-2.1, T-2.2) : `quant features list|build` |
| `labels/`, `backtest/`, `combine/`, `risk/`, `execution/`, `ops/` | M3, M6 à M9, M11 | vides : EPIC-2 et suivants |
