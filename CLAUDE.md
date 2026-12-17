# Sawego Quant

Système de trading quantitatif intraday (crypto Binance, forex HistData).
Spécification complète : PRD.md. Exigences numérotées FR-xxx et NFR-x.

## Commandes
- Installer : `uv sync`
- Tests : `uv run pytest` (causalité seule : `uv run pytest tests/causalite`)
- Qualité : `uv run ruff check . && uv run ruff format --check . && uv run mypy src`
- Configuration : `uv run quant config check`
- Données : `uv run quant data binance` (ou `--source api --no-funding`), `uv run quant data histdata` (ZIP HistData déposés à la main ; option `quant data oanda`, jeton dans `.env`, jamais dans le dépôt), puis `uv run quant qa`
- Mise à jour quotidienne : `uv run quant data update` (ou `--source api`)
- Console : `uv run quant console build`

## Règles non négociables
1. Aucune fuite temporelle. Une valeur à t n'utilise que des données <= t.
   Toute nouvelle feature, étiquette ou signal s'enregistre dans le test
   de perturbation du futur (tests/causalite). Seul src/quant/labels lit le futur.
2. Pas de backtest sans coûts. Les coûts viennent de config/costs.yaml.
3. Décision à la clôture de t, exécution au plus tôt à t+1.
4. HMM : probabilités filtrées (forward) uniquement, jamais predict_proba lissé.
5. Ne jamais effacer ni réécrire research/trials.parquet. Chaque essai compte
   dans le Sharpe déflaté.
6. Ne jamais lire le bloc final de test (20 % les plus récents) sauf via
   `quant lab final <id> --feature ... --confirm`, sur demande explicite de l'utilisateur.
   Une seule lecture par signal ; elle est inscrite au registre des essais avant lecture.
   Modèle panel (H-017, décision du 17/12/2026) : lecture mois par mois, dans l'ordre,
   via `quant xs final --mois AAAA-MM --confirm`, une seule fois par mois et par configuration.
   Toute modification du modèle après un mois est inscrite au registre et ne se juge que sur
   les mois suivants, jamais sur un mois déjà lu.
7. Ne jamais passer en mode live, ni modifier config/risk.yaml (limites,
   paliers de capital), sans demande explicite de l'utilisateur.
8. Aucun secret dans le code, les tests, les journaux ou les commits.

## Façon de travailler
- Une tâche du plan de livraison (T-x.y) à la fois, dans l'ordre des épics.
- Écrire d'abord les tests qui traduisent le critère d'acceptation, puis le code.
- Fonctions pures pour les calculs ; entrées-sorties dans data/, execution/, reports/.
- Code et identifiants en anglais ; messages utilisateur et docs en français.
- Si une exigence doit changer, le dire et proposer la modification du PRD avant de coder.
- Terminer chaque tâche par : tests au vert, ruff et mypy propres, résumé de ce qui a changé.

## Contexte utile
- Phase 1 livrée : BTCUSDT et ETHUSDT, barres 1 min 2022-01 à 2026-11, couverture 99,997 %.
- Un seul trou connu : 24 mars 2023, 12 h 40 UTC, 80 min (arrêt de la plateforme).
- Dukascopy limite le débit : 1 fil, pause de 0,5 s, reprise automatique.
- Binance publie en microsecondes depuis 2025 pour le spot : voir data/binance.py.
