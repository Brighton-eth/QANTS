# PRD Sawego Quant pour Claude Code

Dec 16, 2026 · @brigth

## Résumé

Sawego Quant est un système de trading quantitatif intraday sur crypto et forex, inspiré de la méthode de Renaissance Technologies : beaucoup de signaux faibles, combinés dans un modèle unique, validés statistiquement avant tout euro engagé. Ce PRD décrit ce que Claude Code doit construire, module par module, de la donnée brute à l'exécution, avec des critères d'acceptation vérifiables.

**Objectif produit.** Disposer d'ici 6 mois d'une chaîne complète capable de : télécharger et contrôler les données, tester des hypothèses sans biais, combiner les signaux retenus, dimensionner les positions sous contraintes de risque, trader en paper trading puis en réel avec un capital plafonné à 5 000 €.

**Réorientation du 17 décembre 2026 (EPIC-10).** Après 15 hypothèses testées une par une sur BTC et ETH (une seule couvre les frais), la recherche passe à l'approche la plus proche de Medallion qui reste à notre portée : un panel de 30 à 50 perpétuels USDⓈ-M, des centaines de features faibles réunies dans un modèle unique, un horizon de 4 à 24 h et un portefeuille long/court neutre au marché, validé en walk-forward purgé sur tout l'historique. Les hypothèses isolées deviennent des features de ce modèle. Diagnostic : [Diagnostic et nouvelle approche](https://claude.ai/artifact/GykbacVTBnNH2UiwdXnNhy).

**Ce qui existe déjà (phase 1, livrée le 16 décembre 2026)**

| Élément | État | Emplacement |
| --- | --- | --- |
| Ingestion Binance (barres spot 1 min, funding des perpétuels) | Fait : BTCUSDT, ETHUSDT, janvier 2022 → novembre 2026 | `quant/ingest_binance.py` |
| Ingestion Dukascopy (forex 1 min) | Code prêt, données non téléchargées (limitation de débit) | `quant/ingest_dukascopy.py` |
| Contrôle qualité | Fait : 99,997 % de couverture, 0 doublon, 0 erreur OHLC | `quant/quality.py` |
| Aperçu statistique | Fait : saisonnalité, variance ratio, funding | `quant/explore.py` |
| Régimes de marché (HMM 3 états, filtrage causal) | Fait | `quant/regimes.py` |
| Console mobile | Publiée, données injectées au build | `console/` |

Documents de référence : [cadrage du projet](https://claude.ai/artifact/TJNApinrw13ehzK7E8V41i), [fondements mathématiques](https://claude.ai/artifact/PHHEkdAj37n3zhV27M3jA2), [console](https://claude.ai/artifact/Gdgc1z42Mj3VJvz71WVoyi).

**Non-objectifs**

- Pas de haute fréquence (latence sous la seconde, colocation, market making).
- Pas d'actions, d'options ni de levier supérieur à 3x.
- Pas d'intervention discrétionnaire : aucune fonction ne permet de forcer une position hors du modèle, hors coupe-circuit.
- Pas de lien avec la trésorerie ni les comptes de WeGo Send.
- Pas d'application mobile native : la console reste une page web.

## Utilisateurs et cas d'usage

Deux utilisateurs humains et un utilisateur machine ; chaque cas d'usage correspond à une commande ou à un écran.

| Utilisateur | Besoin | Interface |
| --- | --- | --- |
| Fondateur (chef produit, chercheur) | Suivre l'état du système depuis son téléphone, lancer et lire des tests d'hypothèses | Console mobile, rapports |
| Ingénieur data | Maintenir l'ingestion, le stockage et le contrôle qualité | CLI, logs |
| Claude Code | Implémenter les modules en respectant les règles anti-fuite et les tests | Dépôt, `CLAUDE.md`, ce PRD |

**Cas d'usage principaux**

1. **UC-1 Mettre à jour les données.** Une commande télécharge les mois manquants, reconstruit les fichiers Parquet et relance le contrôle qualité.
2. **UC-2 Tester une hypothèse.** Le chercheur décrit un signal dans le journal (fichier YAML), lance le test et obtient un rapport : IC par horizon, performance nette de coûts en walk-forward, Sharpe déflaté tenant compte de tous les essais passés.
3. **UC-3 Promouvoir un signal.** Un signal qui passe les critères entre dans le registre des signaux et devient une entrée du modèle unique. Un signal prometteur mais pas encore validé peut y entrer comme candidat (FR-COMB-01) ; c'est alors la combinaison qui doit passer les critères.
4. **UC-4 Backtester le modèle combiné.** Simulation événementielle complète avec dimensionnement, limites de risque et coûts.
5. **UC-5 Paper trading.** Le modèle tourne en continu sur les flux réels, sans argent, et compare chaque jour le réel au backtest.
6. **UC-6 Trading réel par paliers.** Même code que UC-5, ordres réels, capital plafonné par palier, coupe-circuit automatique.
7. **UC-7 Consulter la console.** Sur téléphone : régime de marché, signaux, risque, qualité des données, avancement.

## Architecture

*Diagram: De la donnée brute à l’ordre : onze modules en chaîne (architecture cible · 11 modules)*

Les données circulent dans un seul sens, de la source vers l'ordre ; la console et la supervision lisent chaque brique sans jamais écrire dans la chaîne de décision. Le même code sert au backtest, au paper trading et au réel : seul l'adaptateur d'exécution change.

## Exigences fonctionnelles

Onze modules, chacun avec des exigences numérotées ; une exigence est terminée quand son critère d'acceptation passe dans un test automatisé ou une commande documentée.

### M1 · Ingestion

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-ING-01 | Télécharger les barres spot 1 min et le funding Binance pour une liste d'instruments et une période configurées | Les mois déjà présents ne sont pas retéléchargés ; relancer la commande ne modifie aucun fichier |
| FR-ING-02 | Télécharger les barres 1 min des perpétuels USDⓈ-M (prix et volume) | Même schéma que le spot, colonne `venue` = `binance_um` |
| FR-ING-03 | Télécharger le forex 1 min Dukascopy (EUR/USD, GBP/USD, USD/JPY) avec pause et relances | Reprise après interruption sans perte ; erreurs 429 gérées par attente exponentielle |
| FR-ING-04 | Normaliser tous les horodatages en UTC, début de barre, y compris le passage aux microsecondes de Binance en 2025 | Test unitaire sur un fichier de 2024 et un de 2025 |
| FR-ING-05 | Mise à jour incrémentale quotidienne (archives journalières) | Commande `quant data update` ajoute le jour précédent |
| FR-ING-06 | Flux temps réel par WebSocket pour le paper trading et le réel | Barres 1 min reconstruites identiques à l'archive sur 24 h testées |
| FR-ING-07 | Panel de perpétuels USDⓈ-M : barres 1 h et funding pour un univers candidat large, y compris les contrats retirés de la cote (pas de biais du survivant) | Relancer la commande ne retélécharge rien ; un contrat retiré garde son historique jusqu'à sa dernière barre |

### M2 · Contrôle qualité

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-QA-01 | Mesurer couverture, trous, doublons, erreurs OHLC, pics suspects, mouvements extrêmes, volume nul | Rapport `quality.json` conforme au schéma ; reproduit les chiffres de la phase 1 |
| FR-QA-02 | Exclure du calcul de couverture les fermetures normales du forex (week-ends, fêtes) | Aucun week-end compté comme trou sur 2024 |
| FR-QA-03 | Classer chaque instrument : prêt, à surveiller, bloquant | Un doublon injecté dans un fichier de test donne « bloquant » |
| FR-QA-04 | Bloquer toute recherche sur un instrument « bloquant » | Le laboratoire refuse de lancer un test et affiche la raison |

### M3 · Features

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-FEAT-01 | Bibliothèque de features calculées uniquement avec le passé : rendements, volatilité EWMA, z-scores glissants, heure et jour encodés en Fourier, funding, écarts spot/perp, lead-lag BTC→ETH | Test de causalité : modifier les données après t ne change aucune feature à t |
| FR-FEAT-02 | Barres dollar et différenciation fractionnaire en option | Test ADF : série stationnaire à 5 % pour le d choisi |
| FR-FEAT-03 | Cache des features en Parquet, clé = hash de la définition | Changer un paramètre invalide le cache |
| FR-FEAT-04 | Features du panel en coupe transversale : chaque feature est aussi rangée entre instruments à chaque heure (rang centré dans [-0,5 ; 0,5]) ; univers éligible calculé à t avec le seul passé (historique minimal, liquidité glissante) | Test de causalité sur le panel : modifier une barre après t ne change ni l'univers ni aucune feature à t |

### M4 · Régimes

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-REG-01 | HMM gaussien à K états (2 à 4) sur rendements horaires, états ordonnés par volatilité | Reproduit le régime BTC au 30 novembre 2026 (Actif 75 %) avec la graine 7 |
| FR-REG-02 | Probabilités filtrées uniquement (algorithme forward), jamais lissées | Test : la probabilité à t ne change pas quand on ajoute des données après t |
| FR-REG-03 | Réestimation en walk-forward (fenêtre glissante) | Paramètres datés et versionnés |

### M5 · Laboratoire de recherche

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-LAB-01 | Journal des hypothèses : un fichier YAML par hypothèse (intuition, features, horizon, paramètres, critère de succès) écrit avant le test | Un test sans fiche est refusé |
| FR-LAB-02 | Compteur global d'essais : chaque exécution est enregistrée, même abandonnée | Le N du Sharpe déflaté vient de ce compteur |
| FR-LAB-03 | Étiquetage triple barrière et cible rendement/volatilité | Tests sur trajectoires synthétiques connues |
| FR-LAB-04 | IC de Spearman par horizon et par régime | Rapport avec IC(h) pour h = 1, 5, 15, 60, 240 min |
| FR-LAB-05 | Validation walk-forward purgée avec embargo ; bloc final de 20 % verrouillé | Le bloc final ne peut être lu qu'une fois par signal, via une commande explicite qui l'inscrit au journal. Modèle panel (décision du 17/12/2026) : lecture séquentielle mois par mois (`quant xs final`), réentraînement à fenêtre croissante sur les seuls mois déjà révélés, conception figée ; un changement de conception est un nouvel essai, jugé sur les mois non lus |
| FR-LAB-06 | Métriques : Sharpe net, PSR, Sharpe déflaté, MinTRL, perte maximale, nombre de trades, rotation | Valeurs vérifiées contre une implémentation de référence sur séries simulées |
| FR-LAB-07 | Verdict automatique selon les critères de passage | DSR ≥ 0,95 hors échantillon, ≥ 300 trades, rentable après coûts |

### M6 · Moteur de backtest

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-BT-01 | Mode vectorisé rapide pour la recherche, mode événementiel pour la validation | Les deux modes donnent le même P&L brut à 0,1 % près sur un signal simple |
| FR-BT-02 | Modèle de coûts par instrument : frais maker/taker, demi-spread, glissement, funding pour les perpétuels | Fichier de configuration des coûts ; un backtest sans coûts est impossible |
| FR-BT-03 | Simulation d'ordres limites : exécution seulement si le prix traverse le niveau, avec option de file d'attente | Test : un ordre au bid n'est jamais exécuté si le prix ne descend pas sous le bid |
| FR-BT-04 | Décision à la clôture de t, exécution au plus tôt à t+1 | Test anti-fuite dédié |

### M7 · Registre des signaux et modèle unique

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-COMB-01 | Registre des signaux promus et candidats : version, fiche, résultats, date | Un signal ni promu ni candidat ne peut pas entrer dans la combinaison. Candidat (décision du 17/12/2026) : Sharpe net hors échantillon > 0 et IC de même signe sur au moins 4 plis sur 5. Une combinaison qui contient un candidat doit passer seule les critères (DSR ≥ 0,95 avec N = tous les essais) |
| FR-COMB-02 | Combinaison ridge, puis moyenne-variance avec shrinkage de Ledoit-Wolf | Poids réestimés en walk-forward, historique conservé |
| FR-COMB-03 | Poids conditionnés au régime (mélange d'experts) | Option activable ; comparée à la version sans régime dans le rapport |
| FR-COMB-04 | Contribution marginale de chaque signal (IC marginal hors échantillon) | Un signal à contribution négative est signalé |
| FR-COMB-05 | Modèle unique sur panel : ridge puis arbres de gradient, entraînés sur toutes les paires (heure, instrument), cible = rendement futur relatif à la moyenne du panel ; walk-forward à fenêtre croissante, purge de l'horizon et embargo | Rapport : IC de rang par pli et par année, Sharpe net maker et taker d'un portefeuille neutre (rotation et funding inclus) ; chaque configuration compte comme un essai |

### M8 · Risque et dimensionnement

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-RISK-01 | Ciblage de volatilité et quart de Kelly maximum | Test sur série simulée de volatilité connue |
| FR-RISK-02 | Limites dures : 0,5 % de risque par trade, 2 % de perte par jour, levier 3x | Une limite atteinte bloque tout nouvel ordre, testé en simulation |
| FR-RISK-03 | Paliers : perte cumulée de 10 % → retour en paper trading ; 20 % → arrêt et retour en recherche | Transition d'état automatique, journalisée |
| FR-RISK-04 | Coupe-circuit : données manquantes, écart anormal entre prix attendu et prix exécuté, perte de connexion | Toutes les positions fermées et alerte envoyée en moins de 60 s en simulation |
| FR-RISK-05 | Plafond de capital par palier : 1 000 €, 2 500 €, 5 000 € | Le palier suivant exige une validation manuelle dans la configuration |

### M9 · Exécution

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-EXE-01 | Adaptateur d'exchange via ccxt (Binance USDⓈ-M d'abord), même interface en paper et en réel | Un seul paramètre de configuration bascule entre les deux : mode = paper ou mode = live |
| FR-EXE-02 | Ordres limites par défaut, annulation et remplacement après délai configurable | Test sur le testnet Binance |
| FR-EXE-03 | Réconciliation positions et soldes avec l'exchange toutes les minutes | Un écart déclenche le coupe-circuit |
| FR-EXE-04 | Mesure du markout et de l'implementation shortfall pour chaque exécution | Rapport quotidien |

### M10 · Console et rapports

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-UI-01 | Console responsive (tableau de bord sur ordinateur, une colonne et barre d’onglets sur téléphone) : Tableau de bord, Signaux, Données, Avancement, Plan | Aucun débordement à 390 px et 1280 px, aucune erreur JavaScript |
| FR-UI-02 | Cockpit : régime, limites de risque avec consommation réelle, P&L du jour et cumulé dès la phase 4 | Chiffres identiques aux rapports JSON |
| FR-UI-03 | Page par hypothèse : fiche, IC, courbe walk-forward, verdict | Générée à chaque test |
| FR-UI-04 | Respect du système d'interface Sawego (Poppins 400/700/800, palette WeGo Send, mode sombre cockpit) | Revue visuelle |

### M11 · Orchestration et supervision

| ID | Exigence | Critère d'acceptation |
| --- | --- | --- |
| FR-OPS-01 | CLI unique `quant` (data, qa, lab, backtest, paper, live, console) | `quant --help` documente chaque commande |
| FR-OPS-02 | Exécution planifiée sur un VPS (mise à jour des données, rapports, paper trading) | Service redémarré automatiquement après crash |
| FR-OPS-03 | Alertes Telegram ou WhatsApp : coupe-circuit, limite atteinte, données manquantes, rapport quotidien | Message reçu en moins de 60 s en test |
| FR-OPS-04 | Journaux structurés (JSON) de chaque décision, ordre et exécution | Rejouer une journée à partir des journaux redonne les mêmes décisions |

## Exigences non fonctionnelles

La règle numéro un est l'absence de fuite temporelle : un backtest qui regarde l'avenir est pire qu'aucun backtest, car il donne une fausse confiance.

**NFR-1 · Causalité (aucune fuite temporelle)**

- Toute fonction qui produit une valeur à t n'utilise que des données dont l'horodatage est inférieur ou égal à t.
- Chaque feature, étiquette, régime et signal a un test « perturbation du futur » : on modifie les données après t, la valeur à t doit rester identique.
- Les fonctions centrées (`rolling(center=True)`, `shift(-n)` hors étiquetage, lissage forward-backward) sont interdites en dehors du module d'étiquetage, qui les isole et les documente.
- Normalisations et standardisations : statistiques calculées sur la fenêtre d'entraînement uniquement, jamais sur tout l'échantillon.
- Aucun LLM ni modèle pré-entraîné sur des données postérieures à la période testée ne sert de feature en backtest.

**NFR-2 · Reproductibilité**

- Graines aléatoires fixées et enregistrées ; versions des dépendances verrouillées (`uv.lock`).
- Chaque rapport porte : commit Git, hash des données d'entrée, configuration complète, date.
- Relancer un test avec le même commit et les mêmes données redonne des métriques identiques.

**NFR-3 · Tests et qualité de code**

- Couverture de tests d'au moins 85 % sur `features`, `labels`, `validation`, `risk` et `backtest`.
- Tests de propriétés (Hypothesis) pour les fonctions de calcul.
- Intégration continue : ruff, mypy en mode strict sur les modules critiques, pytest.

**NFR-4 · Sécurité**

- Clés d'API uniquement en variables d'environnement ou coffre de secrets, jamais dans le dépôt ni les journaux.
- Clés d'exchange sans droit de retrait, restreintes à l'adresse IP du serveur.
- Le mode réel exige une variable de confirmation explicite en plus de la configuration.

**NFR-5 · Performance**

- Un test d'hypothèse complet (5 ans, 1 instrument, barres 1 min) s'exécute en moins de 5 minutes sur 2 cœurs.
- La boucle de décision temps réel traite une barre en moins de 2 secondes.

**NFR-6 · Observabilité**

- Journaux JSON structurés, horodatés en UTC, conservés 1 an.
- Toute décision de trading est rejouable à partir des journaux.

## Modèle de données

Toutes les séries sont stockées en Parquet, partitionnées par instrument et par mois, interrogées avec DuckDB ; horodatages en UTC, précision microseconde, début de barre.

| Jeu de données | Chemin | Colonnes | Clé |
| --- | --- | --- | --- |
| Barres 1 min | `data/bars/venue=.../instrument=.../month=YYYY-MM/` | ts, open, high, low, close, volume, quote\_volume, trades, taker\_buy\_base | (venue, instrument, ts) |
| Funding | `data/funding/instrument=.../` | ts, interval\_h, funding\_rate | (instrument, ts) |
| Features | `data/features/<hash>/` | ts, instrument, une colonne par feature | (instrument, ts, hash) |
| Régimes | `data/regimes/<version>/` | ts, instrument, p\_calme, p\_actif, p\_stress, model\_version | (instrument, ts, version) |
| Essais | `research/trials.parquet` | trial\_id, hypothesis\_id, started\_at, git\_commit, data\_hash, config\_json, status, sharpe\_net, dsr, n\_trades | trial\_id |
| Registre des signaux | `research/signals.yaml` | id, version, hypothesis\_id, promoted\_at, trial\_id, ic\_oos, notes | (id, version) |
| Ordres et exécutions | `live/orders.parquet`, `live/fills.parquet` | ts, mode, instrument, side, qty, price, type, status, fee, markout\_1m, shortfall | order\_id |
| Rapports | `data/reports/*.json` | quality, explore, regimes, lab, risk, console\_data | fichier |

**Fiche d'hypothèse (journal de recherche)**, écrite avant tout test :

```yaml
id: H-001
titre: Saisonnalité horaire de la volatilité BTC
intuition: >
  La volatilité 1 min culmine vers 14 h UTC (ouverture américaine)
  et creuse vers 5 h UTC ; un retour à la moyenne intraday est plus
  rentable dans les heures calmes.
famille: saisonnalite
instruments: [BTCUSDT]
features: [hour_fourier_k3, ret_z_30m, vol_ewma]
etiquette: {type: triple_barriere, k_sigma: 2.0, horizon_min: 60}
parametres: {seuil_entree_z: 2.0}
critere_succes: {dsr_min: 0.95, trades_min: 300, sharpe_net_min: 1.0}
auteur: bright
cree_le: 2026-12-16
```

## Structure du dépôt et conventions

Un seul paquet Python, un module par brique du modèle ; le code de la phase 1 est migré dans cette structure (EPIC-0).

```text
sawego-quant/
├── CLAUDE.md                 # instructions pour Claude Code (section dédiée)
├── PRD.md                    # ce document exporté en Markdown
├── pyproject.toml            # uv, ruff, mypy, pytest
├── config/
│   ├── instruments.yaml      # instruments, périodes, sources
│   ├── costs.yaml            # frais, spread, glissement par instrument
│   └── risk.yaml             # limites, paliers de capital
├── src/quant/
│   ├── cli.py                # commande unique « quant »
│   ├── data/                 # M1 ingestion, stockage, flux temps réel
│   ├── quality/              # M2 contrôle qualité
│   ├── features/             # M3 features causales
│   ├── regimes/              # M4 HMM, filtrage forward
│   ├── labels/               # triple barrière (seul module autorisé à lire le futur)
│   ├── lab/                  # M5 journal, essais, IC, walk-forward, métriques
│   ├── backtest/             # M6 vectorisé et événementiel, coûts
│   ├── combine/              # M7 registre, ridge, shrinkage, mélange d'experts
│   ├── risk/                 # M8 dimensionnement, limites, coupe-circuit
│   ├── execution/            # M9 adaptateurs ccxt, paper et live
│   ├── reports/              # génération des JSON pour la console
│   └── ops/                  # planification, alertes, journaux
├── console/                  # page mobile (HTML autonome)
├── research/
│   ├── hypotheses/           # une fiche YAML par hypothèse
│   ├── trials.parquet        # tous les essais, jamais effacés
│   └── signals.yaml          # registre des signaux promus
├── data/                     # ignoré par Git
└── tests/                    # miroir de src/quant, plus tests/causalite/
```

| Domaine | Choix |
| --- | --- |
| Langage | Python 3.12, annotations de type partout |
| Paquets | uv, dépendances verrouillées |
| Données | pandas ou polars, pyarrow, DuckDB |
| Modélisation | NumPy, SciPy, scikit-learn, LightGBM, hmmlearn |
| Exchanges | ccxt (REST et WebSocket) |
| CLI | Typer |
| Configuration | Pydantic Settings, fichiers YAML |
| Qualité | ruff (lint et format), mypy, pytest, Hypothesis |
| Déploiement | VPS Linux, systemd, alertes Telegram |

**Conventions**

- Fonctions pures pour tout calcul ; les entrées-sorties restent dans `data/`, `execution/` et `reports/`.
- Nommage en anglais dans le code, documentation et messages utilisateur en français.
- Une pull request par tâche du plan de livraison, avec ses tests et la mise à jour du PRD si une exigence change.

## Plan de livraison

Dix épics dans l'ordre d'exécution ; Claude Code traite une tâche à la fois et ne passe à l'épic suivant que lorsque le critère « terminé quand » de l'épic en cours est atteint.

**EPIC-0 · Fondations (phase 1, semaine 1).** Terminé quand : `quant qa` reproduit les chiffres de la phase 1 depuis la nouvelle structure, intégration continue au vert.

- [x] T-0.1 Créer le dépôt, `pyproject.toml`, uv, ruff, mypy, pytest, intégration continue
- [x] T-0.2 Migrer `ingest_binance`, `ingest_dukascopy`, `quality`, `explore`, `regimes`, `build_console` dans `src/quant/`
- [x] T-0.3 CLI Typer : `quant data`, `quant qa`, `quant console`
- [x] T-0.4 Configuration YAML validée par Pydantic (instruments, coûts, risque)

**EPIC-1 · Fin de la phase données (semaines 1 à 2).** Terminé quand : les 5 instruments sont « prêts » et `costs.yaml` est rempli.

- [x] T-1.1 Barres 1 min des perpétuels USDⓈ-M (FR-ING-02)
- [ ] T-1.2 Forex Dukascopy sur le VPS, avec pause et reprise (FR-ING-03) ; Dukascopy bloquant, source retenue : fichiers HistData importés (`quant data histdata`), OANDA démo en option
- [x] T-1.3 Mise à jour quotidienne incrémentale (FR-ING-05)
- [x] T-1.4 Partitionnement par mois et requêtes DuckDB
- [x] T-1.5 Modèle de coûts : grille de frais en vigueur, demi-spread estimé, glissement prudent par défaut (FR-BT-02)

**EPIC-2 · Features et étiquettes (semaines 2 à 3).** Terminé quand : chaque feature et étiquette passe son test de causalité.

- [x] T-2.1 Bibliothèque de features causales et cache par hash (FR-FEAT-01, 03)
- [x] T-2.2 Suite `tests/causalite/` : perturbation du futur générique, appliquée à toute fonction enregistrée
- [x] T-2.3 Étiquetage triple barrière et cible rendement/volatilité (FR-LAB-03)
- [x] T-2.4 Régimes en walk-forward, versionnés (FR-REG-03)

**EPIC-3 · Laboratoire de recherche (semaines 3 à 5).** Terminé quand : une hypothèse factice sans signal réel obtient un DSR inférieur à 0,5, et une hypothèse synthétique avec signal injecté le détecte.

- [x] T-3.1 Journal YAML et validation des fiches (FR-LAB-01)
- [x] T-3.2 Registre des essais, jamais effacé (FR-LAB-02)
- [x] T-3.3 IC par horizon et par régime (FR-LAB-04)
- [x] T-3.4 Walk-forward purgé avec embargo, bloc final verrouillé (FR-LAB-05)
- [x] T-3.5 Métriques : Sharpe, PSR, Sharpe déflaté, MinTRL (FR-LAB-06)
- [x] T-3.6 Verdict et rapport par hypothèse, page console (FR-LAB-07, FR-UI-03)

**EPIC-4 · Moteur de backtest (semaines 4 à 6).** Terminé quand : mode vectorisé et mode événementiel concordent à 0,1 % sur un signal de référence.

- [x] T-4.1 Mode vectorisé avec coûts obligatoires (FR-BT-01, 02)
- [x] T-4.2 Mode événementiel, ordres limites, décalage t+1 (FR-BT-03, 04)
- [x] T-4.3 Funding payé ou reçu sur les positions en perpétuels

**EPIC-5 · Premières hypothèses (phase 2, semaines 6 à 14).** Terminé quand : 3 signaux indépendants validés, ou 30 hypothèses testées sans succès (retour au cadrage).

- [x] T-5.1 H-001 saisonnalité horaire
- [x] T-5.2 H-002 retour à la moyenne sur 4 h
- [x] T-5.3 H-003 funding extrême
- [ ] T-5.4 Hypothèses suivantes, une par fiche : lead-lag BTC→ETH, positionnement de la foule, annonces macro, momentum intraday

**EPIC-6 · Modèle unique et risque (phase 3, semaines 15 à 18).** Terminé quand : Sharpe net hors échantillon supérieur à 1, perte maximale sous 15 %, au moins 300 trades.

- [x] T-6.1 Registre des signaux et combinaison ridge puis shrinkage (FR-COMB-01, 02)
- [ ] T-6.2 Mélange d'experts par régime (FR-COMB-03)
- [x] T-6.3 Dimensionnement, limites, coupe-circuit en simulation (FR-RISK-01 à 04)
- [ ] T-6.4 Ouverture unique du bloc final de test

**EPIC-7 · Paper trading (phase 4, semaines 19 à 24).** Terminé quand : performance réelle au moins égale à 50 % du backtest sur 6 semaines, aucun incident d'exécution inexpliqué.

- [x] T-7.1 Flux WebSocket et reconstruction des barres (FR-ING-06)
- [x] T-7.2 Adaptateur ccxt sur le testnet Binance (FR-EXE-01, 02)
- [x] T-7.3 Réconciliation, markout, implementation shortfall (FR-EXE-03, 04)
- [ ] T-7.4 Déploiement VPS, alertes, journaux rejouables (FR-OPS-02 à 04)
- [ ] T-7.5 Cockpit avec P&L et consommation réelle des limites (FR-UI-02)

**EPIC-8 · Réel par paliers (phase 5, dès la semaine 25).** Terminé quand : 4 semaines conformes à chaque palier.

- [ ] T-8.1 Clés sans retrait, restreintes par IP, confirmation explicite du mode réel (NFR-4)
- [ ] T-8.2 Palier 1 000 €, puis 2 500 €, puis 5 000 € (FR-RISK-05)

**EPIC-9 · Console (en continu).** Chaque épic met à jour l'écran concerné de la console (FR-UI-01 à 04).

- [x] T-9.1 Page Avancement (EPIC, tâches, PR fusionnées), graphique prix/volume par instrument, export CSV `quant data export`
- [x] T-9.2 Tableau de bord type « trading desk » : KPI, bougies, régime, chaîne de traitement, laboratoire, risque, coûts (données réelles uniquement)

**EPIC-10 · Panel crypto et modèle unique (réorientation du 17/12/2026).** Passe devant EPIC-6 (T-6.2, T-6.4) et la suite d'EPIC-7, qui s'appliqueront au modèle du panel. Terminé quand : verdict chiffré sur la partie recherche (avant le bloc final) ; poursuite si IC de rang moyen hors échantillon ≥ 0,02 et Sharpe net maker ≥ 1, sinon arrêt de l'approche.

- [x] T-10.1 Panel de perpétuels : univers candidat, barres 1 h et funding (FR-ING-07)
- [x] T-10.2 Features en coupe transversale, univers éligible point-in-time, étiquettes relatives (FR-FEAT-04)
- [x] T-10.3 Modèle unique ridge puis arbres, walk-forward purgé, portefeuille neutre et rapport (FR-COMB-05)
- [x] T-10.4 Exécution maker et coûts dans l'optimiseur (pilier 3), seulement si T-10.3 passe
- [ ] T-10.5 Bloc final mois par mois (`quant xs final`), bilan après chaque mois
- [ ] T-10.6 Paper trading du modèle panel sur le compte démo : `quant xs train` (modèle figé sur les mois révélés), `quant xs decide` (à blanc), `quant xs paper --courtier demo` (décision à 00/08/16 h UTC, ordres limites GTX puis marché 55 min après, risque par contrat avec stop = volatilité 8 h, journal data/paper/xs-*.jsonl)
- [x] T-10.7 Moteurs complémentaires (décision du 17/12/2026, étude des concurrents) : `quant xs comptant` (barres 1 h comptant, jambe longue du carry), `quant xs moteur tendance` (H-018, top 12, signe des rendements 24 h à 14 j, taille par volatilité) et `quant xs moteur carry` (H-019, long comptant et court perpétuel si funding versé 72 h > 2e-5/h, sortie < 1e-5/h). Recherche seulement. `quant xs moteur portefeuille` (H-020) : parts de capital inverses à la vol passée 90 j, carry ≤ 1/3, sans levier ajouté.
- [x] T-10.8 Positionnement du panel (H-021) : `quant data` via `xs_metrics` (intérêt ouvert et ratios long/court Binance, archives journalières, 392 contrats du top 50 ; les liquidations historiques ne sont pas publiées gratuitement). `quant xs model --positionnement` (6 features) et `--filtre-squeeze` (pas de court si OI +20 % en 72 h pendant une baisse, ou z foule < −2). Recherche : aucun ne bat E1.
- [x] T-10.9 Après l'arrêt d'E1 (18/12/2026) : `quant xs moteur tendance-majeures` (H-022, BTC/ETH/SOL/BNB, 3-30 j, vol 15 %) et `quant xs moteur base` (H-023, long comptant et court trimestriel si prime > 8 %/an, sortie < 2 % ou 2 j avant échéance ; données `xs_quarterly`). Les deux passent leurs seuils sur la recherche.
- [ ] T-10.10 Programme phase 1 (19/12/2026) : moteurs décorrélés avant un portefeuille figé. `quant xs moteur tendance-forex` (H-025, EURUSD/GBPUSD/USDJPY journaliers depuis console_data.json) : Sharpe 0,10, rejeté. `quant.data.xs_hyperliquid` (funding Hyperliquid depuis mai 2023) et `quant xs moteur ecart-funding` (H-027, court sur la plateforme qui paie le plus, long sur l'autre, BTC et ETH) : Sharpe 2,77 mais +2,5 %/an (seuil 3 %), Sharpe 2025 −2,2 : rejeté. H-028 (déblocages) : fiche pré-déclarée, calendrier seulement dans l'offre payante DefiLlama (300 $/mois). `quant xs moteur nouvelles-cotations` (H-029, court 30 j des perps cotés après mars 2022, 72 h après la cotation, couvert BTC, stop +30 %) : Sharpe 1,18, +61 %/an, perte max 40 %, DSR 0,38, 408 positions (médiane +16 %, stops à −33 % en moyenne, pire −116 %) : rejeté (perte max > 20 %). `quant xs model --top 100 --plafond 0.03 --hors-non-crypto --hypothese H-030` (panel en petits paris, `universe.NON_CRYPTO`) : IC 0,094 mais Sharpe 0,64 limite (brut 30 %/an contre 83 % pour E1) : rejeté ; l'avantage d'E1 venait des noms extrêmes. `quant xs moteur cotations-stop` (H-031, variante a posteriori de H-029 : ordre stop rempli dans la barre via `engines.listing_positions` et `portfolio.simulate_held`, taille /2) : Sharpe 1,19, +29 %/an, perte max 20,1 %, DSR 0,38, pire position −48 % : rejeté de justesse. DÉCISION 19/12 (carte) : H-026 figé (H-022 + H-023 + H-019, parts inverses à la vol 90 j, carry ≤ 1/3, sans levier ajouté ; recherche : Sharpe 1,01, +6,8 %/an, perte max 8,8 %, 32/47 mois gagnants), lu à l'aveugle mois par mois dès juin 2026 via `quant xs final-moteur portefeuille-v2 --mois AAAA-MM --confirm` ; H-031 suivi à part (`xs final-moteur cotations-stop`, non crypto exclus avant lecture), entre au portefeuille seulement si Sharpe > 1 et perte max < 20 % sur juin-novembre. `quant xs trimestriels` et `xs comptant --jusqua`. Juin 2026 lu : H-026 0,00 % (tout le capital sur le moteur base, à l'arrêt depuis mars : vol 90 j ≈ 1e-10, inverse énorme ; tendance seule +8,0 %), H-031 −4,7 %. H-032 (allocation corrigée : moteurs à l'arrêt exclus, plancher de vol 2 %, base ≤ 0,6 ; `xs moteur portefeuille-v3`) : recherche Sharpe 1,00, +14,7 %/an, perte max 12,9 %, 29/47 mois gagnants ; jugé dès juillet seulement. Reste : portefeuille figé H-026 et lecture juin-novembre 2026.

## Fichier CLAUDE.md

À copier tel quel à la racine du dépôt : Claude Code le lit à chaque session, et il résume les règles que ce PRD rend non négociables.

```markdown
# Sawego Quant

Système de trading quantitatif intraday (crypto Binance, forex Dukascopy).
Spécification complète : PRD.md. Exigences numérotées FR-xxx et NFR-x.

## Commandes
- Installer : `uv sync`
- Tests : `uv run pytest` (causalité seule : `uv run pytest tests/causalite`)
- Qualité : `uv run ruff check . && uv run ruff format --check . && uv run mypy src`
- Données : `uv run quant data update` puis `uv run quant qa`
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
   `quant lab final --hypothesis <id>`, sur demande explicite de l'utilisateur.
   Modèle panel (H-017, décision du 17/12/2026) : lecture mois par mois, dans l'ordre,
   via `quant xs final --mois AAAA-MM --confirm`, une seule fois par mois et par configuration.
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
```

## Risques et questions ouvertes

Le risque principal est statistique : trouver par hasard un signal qui n'existe pas. Le PRD y répond par le registre des essais, le Sharpe déflaté et le bloc final verrouillé.

| Risque | Effet | Réponse dans le PRD |
| --- | --- | --- |
| Surapprentissage | Signal brillant en backtest, perdant en réel | FR-LAB-02, 05, 06 ; critère de passage par DSR |
| Fuite temporelle dans le code | Performance fictive | NFR-1, suite tests/causalite, règles 1 à 4 de CLAUDE.md |
| Coûts sous-estimés | Gains absorbés par les frais | FR-BT-02, mesure du markout dès le paper trading |
| Changement de régime | Un signal cesse de fonctionner | IC glissant par signal, coupe-circuit, paliers de perte |
| Incident d'exchange ou de connexion | Positions non contrôlées | Réconciliation chaque minute, coupe-circuit sous 60 s |
| Source de données bloquée | Forex incomplet | Reprise automatique, source de secours à identifier |

**Questions ouvertes**

- [ ] Le capital est-il détenu à titre personnel ou par une société du groupe ? Impact fiscal et réglementaire, à valider avec le comptable.
- [ ] Quelle plateforme pour l'exécution réelle (Binance, Bybit, autre), selon le pays de résidence fiscale et les règles d'accès aux perpétuels ?
- [ ] Quel broker forex, et propose-t-il une API compatible ?
- [ ] Qui porte le dépôt et le VPS côté équipe, et qui relit les pull requests de Claude Code ?
- [ ] Une source de secours pour le forex (broker, autre flux) si Dukascopy reste bloquant ?
