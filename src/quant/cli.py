"""Commande unique ``quant`` (FR-OPS-01)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from quant import settings

app = typer.Typer(
    help="Sawego Quant : données, contrôle qualité, recherche, console.", no_args_is_help=True
)
data_app = typer.Typer(help="Ingestion des données (M1).", no_args_is_help=True)
console_app = typer.Typer(help="Console mobile (M10).", no_args_is_help=True)
config_app = typer.Typer(help="Configuration YAML.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(console_app, name="console")
app.add_typer(config_app, name="config")


@data_app.command("binance")
def data_binance(
    source: Annotated[str, typer.Option(help="archive (data.binance.vision) ou api")] = "archive",
    venue: Annotated[
        str, typer.Option(help="binance_spot (spot) ou binance_um (perpétuels USDⓈ-M)")
    ] = "binance_spot",
    symbol: Annotated[list[str] | None, typer.Option(help="Limiter à ces symboles")] = None,
    start: Annotated[str | None, typer.Option(help="Premier mois YYYY-MM")] = None,
    end: Annotated[str | None, typer.Option(help="Dernier mois YYYY-MM")] = None,
    funding: Annotated[bool, typer.Option(help="Télécharger aussi le funding")] = True,
) -> None:
    """Barres 1 min (spot ou perpétuels) et funding Binance. Les mois présents sont conservés."""
    from quant.data import binance, store

    if venue not in binance.VENUES:
        raise typer.BadParameter("venue : binance_spot ou binance_um")
    if source not in ("archive", "api"):
        raise typer.BadParameter("source : archive ou api")
    cfg = settings.instruments()
    period = settings.Period(start=start or cfg.period.start, end=end or cfg.period.end)
    for inst in cfg.of_kind("crypto"):
        if (symbol and inst.symbol not in symbol) or (venue == "binance_um" and not inst.perp):
            continue
        if source == "api":
            df, missing = binance.klines_api(
                inst.symbol, period.months(), progress=typer.echo, venue=venue
            )
        else:
            df, missing = binance.klines_archive(inst.symbol, period.months(), venue)
        store.write_bars(inst.symbol, df, venue=venue)
        typer.echo(
            f"{inst.symbol} [{venue}] : {len(df):,} barres 1 min ; mois manquants : "
            f"{', '.join(missing) or 'aucun'}"
        )
        if funding and inst.funding:
            f = binance.funding_archive(inst.symbol, period.months())
            store.write_funding(inst.symbol, f)
            typer.echo(f"{inst.symbol} : {len(f):,} taux de funding")


@data_app.command("metrics")
def data_metrics(
    symbol: Annotated[list[str] | None, typer.Option(help="Limiter à ces symboles")] = None,
    start: Annotated[str | None, typer.Option(help="Premier mois YYYY-MM")] = None,
    end: Annotated[str | None, typer.Option(help="Dernier mois YYYY-MM")] = None,
) -> None:
    """Positionnement des perpétuels toutes les 5 min (intérêt ouvert, ratios long/court)."""
    import pandas as pd

    from quant.data import binance, store

    cfg = settings.instruments()
    period = settings.Period(start=start or cfg.period.start, end=end or cfg.period.end)
    months = period.months()
    first = pd.Timestamp(f"{months[0]}-01")
    last = pd.Timestamp(f"{months[-1]}-01") + pd.offsets.MonthEnd(0)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(first, last, freq="D")]
    for inst in cfg.of_kind("crypto"):
        if (symbol and inst.symbol not in symbol) or not inst.perp:
            continue
        df, missing = binance.metrics_archive(inst.symbol, days)
        store.write_metrics(inst.symbol, df)
        typer.echo(
            f"{inst.symbol} : {len(df):,} instantanés 5 min ; jours manquants : {len(missing)}"
            + (f" (premier {missing[0]})" if missing else "")
        )


@data_app.command("update")
def data_update(
    source: Annotated[str, typer.Option(help="archive (journalières) ou api")] = "archive",
    run_qa: Annotated[
        bool, typer.Option("--qa/--no-qa", help="Relancer le contrôle qualité ensuite")
    ] = True,
) -> None:
    """Ajoute les journées complètes manquantes jusqu'à hier (UTC), puis relance quant qa."""
    from datetime import UTC, datetime
    from functools import partial

    from quant.data import binance, store, update

    if source not in ("archive", "api"):
        raise typer.BadParameter("source : archive ou api")
    today = datetime.now(UTC).date()
    get = binance.klines_day_archive if source == "archive" else binance.klines_day_api
    for inst in settings.instruments().of_kind("crypto"):
        venues = ["binance_spot"] + (["binance_um"] if inst.perp else [])
        for venue in venues:
            if not store.has_bars(inst.symbol, venue=venue):
                typer.echo(f"{inst.symbol} [{venue}] : aucune série, lancer « quant data binance »")
                continue
            old = store.read_bars(inst.symbol, venue=venue)
            if "venue" not in old.columns:
                old["venue"] = venue
            df, added, missing = update.update_series(
                old, today, partial(get, inst.symbol, venue=venue)
            )
            if added:
                store.write_bars(inst.symbol, df, venue=venue)
            msg = f"{inst.symbol} [{venue}] : +{len(df) - len(old):,} barres, {len(added)} jour(s)"
            if missing:
                msg += f" ; {missing[0]} pas encore publié"
            typer.echo(msg)
    if run_qa:
        qa()


@data_app.command("dukascopy")
def data_dukascopy(
    symbol: Annotated[list[str] | None, typer.Option(help="Limiter à ces paires")] = None,
) -> None:
    """Forex 1 min Dukascopy (long : débit limité, reprise automatique depuis le cache)."""
    from quant.data import dukascopy, store

    cfg = settings.instruments()
    for inst in cfg.of_kind("forex"):
        if symbol and inst.symbol not in symbol:
            continue
        assert inst.price_factor is not None
        df = dukascopy.bars(inst.symbol, inst.price_factor, cfg.period.start, cfg.period.end)
        store.write_bars(inst.symbol, df, venue=inst.venue)
        typer.echo(f"{inst.symbol} : {len(df):,} barres 1 min")


@data_app.command("histdata")
def data_histdata(
    folder: Annotated[Path | None, typer.Option(help="défaut : data/raw/histdata")] = None,
) -> None:
    """Forex 1 min depuis les ZIP HistData téléchargés à la main (sans compte)."""
    from quant.data import histdata, store

    cfg = settings.instruments()
    found = histdata.scan(folder)
    for inst in cfg.of_kind("forex"):
        df = histdata.bars(found.get(inst.symbol, []))
        if df.empty:
            typer.echo(f"{inst.symbol} : aucun fichier trouvé")
            continue
        df["venue"] = "histdata"
        written = store.write_bars(inst.symbol, df, venue="histdata")
        months = histdata.coverage(df)
        missing = [m for m in cfg.period.months() if m not in months]
        msg = f"{inst.symbol} : {len(df):,} barres, {months[0]} -> {months[-1]}"
        msg += f", {len(written)} mois écrits"
        if missing:
            msg += f" ; {len(missing)} mois manquants, dont {', '.join(missing[:3])}"
        typer.echo(msg)


@data_app.command("oanda")
def data_oanda(
    symbol: Annotated[list[str] | None, typer.Option(help="Limiter à ces paires")] = None,
    check: Annotated[bool, typer.Option(help="Vérifier seulement le jeton")] = False,
) -> None:
    """Forex 1 min via l'API OANDA (compte démo) ; jeton dans .env, reprise automatique."""
    from quant.data import oanda, store

    cfg = settings.instruments()
    try:
        sess = oanda.session(oanda.load_token())
        if check:
            typer.echo(f"Jeton OANDA valide : {oanda.check(sess, cfg.sources.oanda)} compte(s).")
            return
        for inst in cfg.of_kind("forex"):
            if symbol and inst.symbol not in symbol:
                continue
            df = oanda.bars(inst.symbol, cfg.period.start, cfg.period.end, sess, cfg.sources.oanda)
            df["venue"] = "oanda"
            months = store.write_bars(inst.symbol, df, venue="oanda")
            typer.echo(f"{inst.symbol} : {len(df):,} barres 1 min, {len(months)} mois écrits")
    except oanda.OandaError as e:
        typer.echo(f"Erreur : {e}", err=True)
        raise typer.Exit(1) from e


@data_app.command("migrate")
def data_migrate() -> None:
    """Convertit les fichiers à plat de data/parquet/ en partitions mensuelles (une fois)."""
    from quant.data import store

    for x in store.migrate_flat(settings.STORE) or ["rien à migrer dans data/parquet/"]:
        typer.echo(x)


@data_app.command("query")
def data_query(
    sql: Annotated[str, typer.Argument(help="SQL DuckDB sur les vues bars et funding")],
) -> None:
    """Exemple : quant data query "SELECT instrument, count(*) FROM bars GROUP BY 1"."""
    from quant.data import store

    typer.echo(store.query(sql).to_string(max_rows=50))


@data_app.command("export")
def data_export(
    symbol: Annotated[str, typer.Argument(help="ex. BTCUSDT")],
    start: Annotated[str, typer.Option(help="premier jour, YYYY-MM-DD (UTC)")],
    end: Annotated[str | None, typer.Option(help="dernier jour inclus ; défaut : start")] = None,
    venue: Annotated[str, typer.Option(help="binance_spot ou binance_um")] = "binance_spot",
    freq: Annotated[str, typer.Option(help="1min, 1h ou 1d")] = "1min",
    out: Annotated[Path | None, typer.Option(help="fichier CSV ; défaut : data/exports/")] = None,
    sep: Annotated[str, typer.Option(help="séparateur de colonnes")] = ";",
    decimal: Annotated[str, typer.Option(help="séparateur décimal")] = ",",
) -> None:
    """Exporte des barres en CSV lisible dans Excel (aucun lecteur Parquet requis)."""
    from quant.data import export

    last = end or start
    df = export.bars_between(symbol, start, last, venue, freq)
    tag = start if last == start else f"{start}_{last}"
    path = out or settings.DATA / "exports" / f"{symbol}_{venue}_{freq}_{tag}.csv"
    export.to_csv(df, path, sep, decimal)
    typer.echo(f"{len(df)} lignes écrites dans {path}")


costs_app = typer.Typer(help="Modèle de coûts (FR-BT-02).", no_args_is_help=True)
app.add_typer(costs_app, name="costs")


@costs_app.command("show")
def costs_show() -> None:
    """Affiche le coût aller-retour d'un ordre au marché et d'un ordre limite par venue."""
    from quant.backtest.costs import BP, CostModel

    for venue in settings.load_costs().venues:
        m = CostModel.for_venue(venue)
        typer.echo(
            f"{venue:13} aller-retour taker {2 * m.rate('taker') / BP:5.2f} pb, "
            f"maker {2 * m.rate('maker') / BP:5.2f} pb, funding {'oui' if m.funding else 'non'}"
        )


@costs_app.command("estimate")
def costs_estimate() -> None:
    """Estime le demi-spread (Abdi-Ranaldo) sur les barres -> data/reports/costs.json."""
    import json

    from quant.backtest.costs import calibration_report
    from quant.data import store

    out = []
    for inst in settings.instruments().instruments:
        venues = [inst.venue] + (["binance_um"] if inst.perp else [])
        for venue in venues:
            if not store.has_bars(inst.symbol, venue=venue):
                continue
            bars = store.read_bars(inst.symbol, ["ts", "high", "low", "close"], venue=venue)
            r = {"instrument": inst.symbol, **calibration_report(bars, venue)}
            out.append(r)
            verdict = "prudent" if r["config_prudent"] else "SOUS-ESTIMÉ"
            typer.echo(
                f"{inst.symbol} [{venue}] demi-spread 90 j {r['half_spread_bp_90d']} pb, "
                f"config {r['half_spread_bp_config']} pb : {verdict}"
            )
    settings.ensure_dirs()
    (settings.REPORTS / "costs.json").write_text(json.dumps({"costs": out}, indent=1))


lab_app = typer.Typer(help="Laboratoire de recherche (M5).", no_args_is_help=True)
app.add_typer(lab_app, name="lab")


@lab_app.command("check")
def lab_check() -> None:
    """Valide toutes les fiches de research/hypotheses/."""
    from quant.lab import journal

    fiches = journal.load_all()
    bad = 0
    for hid, h in fiches.items():
        if isinstance(h, str):
            bad += 1
            typer.echo(f"{hid} : INVALIDE\n{h}")
        else:
            typer.echo(f"{hid} : ok ({h.statut}) {h.titre}")
    if bad:
        raise typer.Exit(1)


@lab_app.command("trials")
def lab_trials() -> None:
    """Résumé du registre des essais (research/trials.parquet)."""
    from quant.lab import trials

    cur = trials.current()
    typer.echo(f"{trials.n_trials()} essai(s) enregistré(s), N du Sharpe déflaté")
    if len(cur):
        typer.echo(cur.groupby(["hypothesis_id", "status"]).size().to_string())


@lab_app.command("ic")
def lab_ic(
    hypothesis: Annotated[str, typer.Argument(help="fiche, ex. H-002")],
    feature: Annotated[list[str], typer.Option(help="ex. ret_z:h=240 (répétable)")],
    symbol: Annotated[
        list[str] | None, typer.Option(help="défaut : instruments de la fiche")
    ] = None,
    horizons: Annotated[
        str | None, typer.Option(help="minutes séparées par des virgules, ex. 240,480,1440")
    ] = None,
) -> None:
    """IC de Spearman par horizon (1 à 240 min) et par régime, hors bloc final (FR-LAB-04)."""
    from quant.lab import ic, journal

    hs = tuple(int(h) for h in horizons.split(",")) if horizons else ic.HORIZONS
    try:
        rep = ic.run(hypothesis, feature, symbol, hs)
    except journal.HypothesisRefused as e:
        typer.echo(f"Refusé : {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Partie recherche jusqu'au {rep['research_end'][:10]} (bloc final exclu)")
    for sym, r in rep["instruments"].items():
        typer.echo(f"\n{sym}  essai {r['trial_id']}")
        for col, entry in r["features"].items():
            cells = "  ".join(
                f"{x['h']:>4}m {x['ic']:+.4f} (t {x['t']:+.1f})" if x["ic"] is not None else "—"
                for x in entry["all"]
            )
            typer.echo(f"  {col:<32} {cells}")
            if "folds" in entry:
                stab = "  ".join(
                    f"{x['h']:>3}m {x['stable']:.0%}" if x["stable"] is not None else "—"
                    for x in entry["folds"]["summary"]
                )
                typer.echo(f"  {'  même signe sur les plis':<32} {stab}")


@lab_app.command("final")
def lab_final(
    hypothesis: Annotated[str, typer.Argument(help="fiche, ex. H-002")],
    feature: Annotated[list[str], typer.Option(help="même signal que pour quant lab ic")],
    symbol: Annotated[
        list[str] | None, typer.Option(help="défaut : instruments de la fiche")
    ] = None,
    confirm: Annotated[
        bool, typer.Option("--confirm", help="lecture unique du bloc final, inscrite au journal")
    ] = False,
) -> None:
    """Lit le bloc final (20 % récents) UNE fois pour ce signal (FR-LAB-05)."""
    from quant.lab import final, ic, journal, split

    if not confirm:
        typer.echo(
            f"Bloc final verrouillé (depuis le {split.final_block_start().date()}). "
            "Une seule lecture par signal : relancer avec --confirm sur demande explicite.",
            err=True,
        )
        raise typer.Exit(1)
    try:
        rep = ic.run_final(hypothesis, feature, symbol, confirm=True)
    except (journal.HypothesisRefused, final.FinalBlockLocked) as e:
        typer.echo(f"Refusé : {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Bloc final ouvert, essai {rep['trial_id']} (lecture définitive)")
    for sym, r in rep["instruments"].items():
        typer.echo(f"\n{sym}  {r['period'][0][:10]} -> {r['period'][1][:10]}")
        for col, entry in r["features"].items():
            cells = "  ".join(
                f"{x['h']:>4}m {x['ic']:+.4f} (t {x['t']:+.1f})" if x["ic"] is not None else "—"
                for x in entry["all"]
            )
            typer.echo(f"  {col:<32} {cells}")


def _hours(text: str | None) -> list[int] | None:
    """« 0-7,22 » -> [0..7, 22]."""
    if not text:
        return None
    out: set[int] = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    if not out <= set(range(24)):
        raise typer.BadParameter("heures entre 0 et 23")
    return sorted(out)


@lab_app.command("backtest")
def lab_backtest(
    hypothesis: Annotated[str, typer.Argument(help="fiche, ex. H-002")],
    feature: Annotated[str, typer.Option(help="signal, ex. ret_z:h=60")],
    seuil: Annotated[float | None, typer.Option(help="défaut : seuil_entree_z de la fiche")] = None,
    hold: Annotated[int | None, typer.Option(help="minutes ; défaut : horizon de la fiche")] = None,
    direction: Annotated[str, typer.Option(help="reversion ou tendance")] = "reversion",
    venue: Annotated[
        str | None, typer.Option(help="ex. binance_um (défaut : fiche, sinon spot)")
    ] = None,
    symbol: Annotated[
        list[str] | None, typer.Option(help="défaut : instruments de la fiche")
    ] = None,
    heures: Annotated[
        str | None, typer.Option(help="entrées seulement à ces heures UTC, ex. 0-7")
    ] = None,
    colonne: Annotated[
        str | None, typer.Option(help="colonne de la feature, ex. z (défaut : la première)")
    ] = None,
    cote: Annotated[str, typer.Option(help="deux, long ou court")] = "deux",
    ordres: Annotated[
        str, typer.Option(help="marche (taker) ou limite (maker, mode événementiel)")
    ] = "marche",
) -> None:
    """Backtest net de coûts, walk-forward hors bloc final ; essai inscrit, verdict à jour."""
    from typing import cast

    from quant.backtest.vectorized import BacktestRefused
    from quant.lab import backtest, journal

    if ordres not in ("marche", "limite"):
        typer.echo("ordres : marche ou limite", err=True)
        raise typer.Exit(1)
    if cote not in ("deux", "long", "court"):
        typer.echo("cote : deux, long ou court", err=True)
        raise typer.Exit(1)
    if direction not in ("reversion", "tendance"):
        typer.echo("direction : reversion ou tendance", err=True)
        raise typer.Exit(1)
    try:
        hyp = journal.require_testable(hypothesis)
        par = hyp.parametres
        thr = (
            seuil
            if seuil is not None
            else float(par.get("seuil_entree_z", par.get("seuil_funding_z", 2.0)))
        )
        h = hold if hold is not None else hyp.etiquette.horizon_min
        excl = hyp.parametres.get("exclure_regime")
        rep = backtest.run(
            hyp.id,
            feature,
            thr,
            h,
            cast(backtest.Direction, direction),
            venue,
            symbol,
            str(excl) if excl else None,
            _hours(heures),
            colonne,
            cast(backtest.Side, cote),
            cast(backtest.Orders, ordres),
        )
    except (journal.HypothesisRefused, BacktestRefused, FileNotFoundError, KeyError) as e:
        typer.echo(f"Refusé : {e}", err=True)
        raise typer.Exit(1) from e
    o = rep["oos"]
    typer.echo(f"{hyp.id} · essai {rep['trial_id']} · venue {rep['config']['venue']}")
    for sym, r in rep["instruments"].items():
        typer.echo(
            f"  {sym:<8} {r['trades']:>6} trades  brut/trade {r['brut_par_trade_pb']:+.2f} pb  "
            f"coût A/R {r['cout_aller_retour_pb']:.1f} pb  net {r['net']:+.4f}"
        )
    typer.echo(
        f"Hors échantillon : Sharpe net {o['sharpe_net']:+.2f}  DSR {o['dsr']:.3f}  "
        f"trades {o['n_trades']}  perte max {o['perte_max']:.1%}  (N essais {o['n_essais']})"
    )


@lab_app.command("verdict")
def lab_verdict(hypothesis: Annotated[str, typer.Argument(help="fiche, ex. H-002")]) -> None:
    """Verdict (critères de passage, pré-filtre IC) -> data/reports/lab/<H>/verdict.json."""
    from quant.lab import journal, verdict

    try:
        v = verdict.build(hypothesis)
    except journal.HypothesisRefused as e:
        typer.echo(f"Refusé : {e}", err=True)
        raise typer.Exit(1) from e
    labels = {"valide": "VALIDÉE", "rejete": "REJETÉE", "en_attente": "EN ATTENTE DE BACKTEST"}
    typer.echo(f"{v['id']} · {v['fiche']['titre']} : {labels[v['verdict']]}")
    for c in v["criteres"]:
        mark = {True: "ok", False: "échec", None: "à mesurer"}[c["ok"]]
        val = "—" if c["valeur"] is None else f"{c['valeur']:.3f}"
        typer.echo(f"  {c['name']:<34} {val:>8}  seuil {c['seuil']:<6} {mark}")
    ok = [f"{x['feature']}@{x['h']}m" for x in v["ic_prefiltre"] if x["passe"]]
    typer.echo(f"  Pré-filtre IC (indicatif) : {', '.join(ok) if ok else 'aucun'}")


@lab_app.command("folds")
def lab_folds(
    symbol: Annotated[str, typer.Argument(help="ex. BTCUSDT")],
    n_folds: Annotated[int, typer.Option(help="nombre de plis")] = 5,
    horizon: Annotated[str, typer.Option(help="durée d'étiquette purgée")] = "240min",
    embargo: Annotated[str, typer.Option(help="marge avant chaque test")] = "1D",
) -> None:
    """Plis walk-forward purgés de la partie recherche (aucune donnée du bloc final)."""
    import pandas as pd

    from quant.data.panel import build_panel
    from quant.lab import split, walkforward

    idx = pd.DatetimeIndex(split.research_part(build_panel(symbol)).index)
    for f in walkforward.folds(idx, n_folds, horizon, embargo):
        end = str(f.train_end)[:16] if f.train_end is not None else "—"
        typer.echo(
            f"pli {f.k}  apprentissage -> {end} ({f.n_train:>9,})   "
            f"test {str(f.test_start)[:16]} -> {str(f.test_end)[:16]} ({f.n_test:>9,})"
        )
    typer.echo(f"Bloc final verrouillé à partir du {split.final_block_start().date()}")


features_app = typer.Typer(help="Features causales (M3).", no_args_is_help=True)
app.add_typer(features_app, name="features")


@features_app.command("list")
def features_list() -> None:
    """Liste les features enregistrées et leurs paramètres par défaut."""
    from quant.features import REGISTRY

    for d in REGISTRY.values():
        doc = (d.fn.__doc__ or "").strip().splitlines()[0]
        typer.echo(f"{d.name:13} {d.defaults!s:32} {doc}")


@features_app.command("build")
def features_build(
    symbol: Annotated[str, typer.Argument(help="Instrument, ex. ETHUSDT")],
    start: Annotated[str | None, typer.Option(help="Premier mois YYYY-MM")] = None,
    end: Annotated[str | None, typer.Option(help="Dernier mois YYYY-MM")] = None,
) -> None:
    """Calcule le jeu de features par défaut (ou le lit depuis le cache)."""
    from quant.data import feature_cache, panel
    from quant.features import DEFAULT_SET, REGISTRY

    p = panel.build_panel(symbol, start, end)
    specs = [s for s in DEFAULT_SET if all(c in p.columns for c in REGISTRY[s.name].needs)]
    feats, cached = feature_cache.load_or_compute(p, specs, symbol)
    typer.echo(
        f"{symbol} : {feats.shape[1]} colonnes, {len(feats):,} lignes "
        f"({'cache' if cached else 'calculé'}) ; ignorées faute de données : "
        f"{', '.join(s.label for s in DEFAULT_SET if s not in specs) or 'aucune'}"
    )


@app.command("qa")
def qa() -> None:
    """Contrôle qualité de tous les instruments présents -> data/reports/quality.json."""
    from quant.quality import checks

    rep = checks.run()
    if not rep["instruments"]:
        typer.echo("Aucune donnée : lancer d'abord « quant data binance ».")
        raise typer.Exit(1)
    for r in rep["instruments"]:
        typer.echo(
            f"{r['instrument']:8} {r['status']:9} couverture {r['coverage']:.4%}  "
            f"barres {r['bars']:,}  trous {r['gap_episodes']} ({r['missing_minutes']} min)  "
            f"doublons {r['duplicates']}  OHLC {r['ohlc_errors']}  "
            f"extrêmes {r['extreme_moves']}  pics suspects {r['suspect_spikes']}"
        )
    for f in rep["funding"]:
        typer.echo(
            f"{f['instrument']:8} funding {f['payments']} paiements, "
            f"intervalles anormaux {f['abnormal_intervals']}"
        )


@app.command("explore")
def explore() -> None:
    """Aperçu statistique exploratoire -> data/reports/explore.json."""
    from quant.lab import explore as ex

    for c in ex.run()["crypto"]:
        hv = max(c["hour_vol_ratio"], key=lambda x: x["ratio"])
        typer.echo(
            f"{c['instrument']} : heure la plus agitée {hv['hour']} h UTC "
            f"({hv['ratio']}x) ; VR {c['variance_ratio_12m']}"
        )


@app.command("regimes")
def regimes(
    walk_forward: Annotated[
        bool, typer.Option("--walk-forward", help="Réestimation glissante versionnée (FR-REG-03)")
    ] = False,
) -> None:
    """Régimes HMM 3 états, filtrage causal -> data/reports/regimes.json (ou data/regimes/)."""
    from quant.regimes import hmm

    if walk_forward:
        for line in hmm.run_walk_forward():
            typer.echo(line)
        return
    for x in hmm.run()["regimes"]:
        typer.echo(f"{x['instrument']} au {x['as_of']} : {x['current']}")


@console_app.command("build")
def console_build() -> None:
    """Régénère console/index.html à partir des rapports JSON."""
    from quant.reports import console

    typer.echo(f"Console écrite : {console.build()}")


@config_app.command("check")
def config_check() -> None:
    """Valide instruments.yaml, costs.yaml et risk.yaml."""
    i = settings.load_instruments()
    c = settings.load_costs()
    r = settings.load_risk()
    typer.echo(
        f"instruments.yaml : {len(i.instruments)} instruments, {i.period.start} -> {i.period.end}"
    )
    typer.echo(f"costs.yaml : {', '.join(c.venues)}")
    typer.echo(
        f"risk.yaml : mode {r.mode}, plafond actuel {r.capital_cap_eur:.0f} €, "
        f"levier max {r.max_leverage}x"
    )


if __name__ == "__main__":
    app()


combine_app = typer.Typer(help="Combinaison des signaux (M7).", no_args_is_help=True)
app.add_typer(combine_app, name="combine")


@combine_app.command("signals")
def combine_signals() -> None:
    """Registre des signaux (research/signals.yaml) : statut et résultats."""
    from quant.combine import registry

    for s in registry.load().signals:
        typer.echo(
            f"{s.id}  {s.statut:<9} {s.hypothesis_id}  {s.feature}"
            f"{':' + s.column if s.column else ''}  signe {s.sign:+d}  "
            f"Sharpe {s.sharpe_net:.2f}  DSR {s.dsr:.3f}  {','.join(s.instruments)}"
        )


@combine_app.command("run")
def combine_run(
    hypothesis: Annotated[str, typer.Argument(help="fiche de combinaison, ex. H-008")],
    seuil: Annotated[float | None, typer.Option(help="défaut : seuil_entree_z")] = None,
    hold: Annotated[int | None, typer.Option(help="minutes ; défaut : horizon")] = None,
    alpha: Annotated[float | None, typer.Option(help="pénalité ridge")] = None,
    ordres: Annotated[str, typer.Option(help="marche ou limite")] = "limite",
) -> None:
    """Ridge walk-forward sur les signaux du registre, puis backtest net ; essai inscrit."""
    from typing import cast

    from quant.backtest.vectorized import BacktestRefused
    from quant.combine import registry
    from quant.combine import run as crun
    from quant.lab import backtest, journal

    try:
        hyp = journal.require_testable(hypothesis)
        par = hyp.parametres
        h = hyp.etiquette.horizon_min
        rep = crun.run(
            hyp.id,
            seuil if seuil is not None else float(par.get("seuil_entree_z", 2.0)),
            hold if hold is not None else h,
            h,
            alpha if alpha is not None else float(par.get("alpha", 1.0)),
            orders=cast(backtest.Orders, ordres),
        )
    except (journal.HypothesisRefused, BacktestRefused, registry.NotPromoted, KeyError) as e:
        typer.echo(f"Refusé : {e}", err=True)
        raise typer.Exit(1) from e
    o = rep["oos"]
    sig = ", ".join(f"{s['id']} ({s['statut']})" for s in rep["config"]["signaux"])
    typer.echo(f"{hyp.id} · essai {rep['trial_id']} · signaux {sig}")
    for sym, r in rep["instruments"].items():
        typer.echo(
            f"  {sym:<8} {r['trades']:>6} trades  brut/trade {r['brut_par_trade_pb']:+.2f} pb  "
            f"coût A/R {r['cout_aller_retour_pb']:.1f} pb  net {r['net']:+.4f}"
        )
    typer.echo(
        f"Hors échantillon : Sharpe net {o['sharpe_net']:+.2f}  DSR {o['dsr']:.3f}  "
        f"trades {o['n_trades']}  perte max {o['perte_max']:.1%}  (N essais {o['n_essais']})"
    )


risk_app = typer.Typer(
    help="Couche de risque (M8) : dimensionnement, limites.", no_args_is_help=True
)
app.add_typer(risk_app, name="risk")


@risk_app.command("simulate")
def risk_simulate(
    hypothesis: Annotated[str, typer.Argument(help="fiche backtestée, ex. H-006")],
) -> None:
    """Applique ciblage de volatilité et paliers de perte au backtest -> data/reports/risk/."""
    from quant.risk import simulate

    out = simulate.run(hypothesis)
    typer.echo(
        f"{hypothesis} : capital {out['capital_eur']:.0f} € -> {out['final_eur']:.2f} € "
        f"(sans couche de risque {out['final_sans_risque_eur']:.2f} €)"
    )
    typer.echo(
        f"  perte max {out['perte_max']:.1%} (sans : {out['perte_max_sans_risque']:.1%}) ; "
        f"exposition moyenne {out['exposition_moyenne']:.2f} ; "
        f"jours à la limite journalière {out['jours_limite_journaliere']}"
    )
    for e in out["evenements"]:
        typer.echo(f"  {e['ts'][:10]}  {e['event']}  {e.get('drawdown', '')}")


paper_app = typer.Typer(help="Paper trading (EPIC-7) : compte démo Binance.", no_args_is_help=True)
app.add_typer(paper_app, name="paper")


@paper_app.command("replay")
def paper_replay(
    start: Annotated[str, typer.Option(help="premier jour, ex. 2024-03-01")],
    end: Annotated[str, typer.Option(help="dernier jour, ex. 2024-03-31")],
    symbol: Annotated[list[str] | None, typer.Option(help="défaut : BTCUSDT, ETHUSDT")] = None,
) -> None:
    """Rejoue l'historique dans la boucle de paper trading (simulateur, sans réseau)."""
    from quant.execution import paper

    syms = symbol or ["BTCUSDT", "ETHUSDT"]
    trader, broker = paper.replay(syms, start, end)
    entries = [e for e in trader.events if e["event"] == "cible" and e["cible"] != 0]
    typer.echo(
        f"{start} → {end} : {len(entries)} entrées, {len(broker.fills)} exécutions, "
        f"capital {broker.equity():.2f} € (départ 1000 €)"
    )


@paper_app.command("run")
def paper_run(
    courtier: Annotated[str, typer.Option(help="demo (compte démo Binance) ou sim")] = "demo",
    minutes: Annotated[int | None, typer.Option(help="durée ; défaut : sans fin")] = None,
    symbol: Annotated[list[str] | None, typer.Option(help="défaut : BTCUSDT, ETHUSDT")] = None,
) -> None:
    """Paper trading en direct du signal de foule ; journal dans data/paper/."""
    import asyncio

    from quant.execution import broker as brk
    from quant.execution import paper

    syms = symbol or ["BTCUSDT", "ETHUSDT"]
    if courtier == "demo":
        try:
            b: brk.Broker = brk.DemoBroker()
        except brk.BrokerError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from e
    else:
        b = brk.SimBroker(cash=1000.0)
    trader = asyncio.run(paper.run_live(syms, b, simulated=courtier == "sim", minutes=minutes))
    typer.echo(f"Arrêt : {len(trader.events)} événements journalisés dans data/paper/")


@paper_app.command("report")
def paper_report(
    jour: Annotated[
        str | None, typer.Option(help="jour UTC, ex. 2026-12-17 ; défaut : hier")
    ] = None,
) -> None:
    """Qualité d'exécution d'une journée : glissement, markout, implementation shortfall."""
    import pandas as pd

    from quant import settings
    from quant.execution import report

    day = jour or (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rep = report.build(day, settings.DATA / "paper", settings.DATA / "reports" / "paper")
    if not rep["executions"] and not rep["decisions"]:
        typer.echo(f"{day} : aucun événement dans data/paper/{day}.jsonl")
        return
    for k, v in rep.items():
        if k not in ("jour", "detail"):
            typer.echo(f"{k:24} {v}")
    typer.echo(f"Rapport : data/reports/paper/{day}.json")


xs_app = typer.Typer(help="Panel de perpétuels et modèle unique (EPIC-10).", no_args_is_help=True)
app.add_typer(xs_app, name="xs")


@xs_app.command("data")
def xs_data_cmd(
    symbols: Annotated[str, typer.Option(help="Liste séparée par des virgules ; vide = tous")] = "",
    workers: Annotated[int, typer.Option(help="Téléchargements en parallèle")] = 8,
) -> None:
    """Barres 1 h et funding de tous les perpétuels USDT, contrats retirés compris (FR-ING-07)."""
    from quant.data import xs

    done = xs.ingest([s for s in symbols.split(",") if s] or None, workers=workers)
    typer.echo(f"{len(done)} contrats avec des barres")


@xs_app.command("model")
def xs_model_cmd(
    top: Annotated[int, typer.Option(help="Taille de l'univers (liquidité glissante 30 j)")] = 50,
    essais_hors_registre: Annotated[
        int,
        typer.Option(help="Essais comptés ailleurs (registre du PC, explorations) ajoutés au N"),
    ] = 0,
    modeles: Annotated[str, typer.Option(help="ridge,hgb")] = "ridge,hgb",
    horizons: Annotated[str, typer.Option(help="Horizons en heures")] = "8,24",
    tampon: Annotated[float, typer.Option(help="Zone morte des poids (fraction du capital)")] = 0.0,
    etiquette: Annotated[str, typer.Option(help="Suffixe des fichiers du rapport")] = "",
    plancher_funding: Annotated[
        float | None, typer.Option(help="Pas de court si funding versé 72 h < plancher (par h)")
    ] = None,
    age_min_court: Annotated[
        int | None, typer.Option(help="Pas de court sur un contrat coté depuis moins de N heures")
    ] = None,
    neutraliser: Annotated[
        bool, typer.Option("--neutraliser", help="Scores neutralisés de la taille et de la vol")
    ] = False,
    longs_couverts: Annotated[
        bool, typer.Option("--longs-couverts", help="Longs alts seulement, couverture BTC/ETH")
    ] = False,
    cible_vol: Annotated[
        float | None, typer.Option(help="Cible de volatilité annuelle (surcouche de risque)")
    ] = None,
    positionnement: Annotated[
        bool, typer.Option("--positionnement", help="Ajoute intérêt ouvert et ratios long/court")
    ] = False,
    filtre_squeeze: Annotated[
        bool, typer.Option("--filtre-squeeze", help="Pas de court si risque de squeeze (H-021)")
    ] = False,
    plafond: Annotated[float, typer.Option(help="Poids maximal par contrat")] = 0.10,
    hypothese: Annotated[
        str | None, typer.Option(help="Fiche inscrite au registre (défaut H-017 ou H-021)")
    ] = None,
    hors_non_crypto: Annotated[
        bool, typer.Option("--hors-non-crypto", help="Exclut métaux, énergie, actions, ETF")
    ] = False,
) -> None:
    """Walk-forward purgé du modèle unique sur la partie recherche (FR-COMB-05)."""
    from quant.reports import xs_model

    xs_model.run(
        top=top,
        n_trials_extra=essais_hors_registre,
        models=tuple(modeles.split(",")),
        horizons=tuple(int(h) for h in horizons.split(",")),
        buffer=tampon,
        tag=etiquette,
        funding_floor=plancher_funding,
        min_short_age_h=age_min_court,
        neutralize=neutraliser,
        vol_target=cible_vol,
        long_hedge=longs_couverts,
        positioning=positionnement,
        squeeze_filter=filtre_squeeze,
        cap=plafond,
        hypothesis=hypothese,
        exclude_non_crypto=hors_non_crypto,
        progress=typer.echo,
    )
    typer.echo(f"Rapport : {xs_model.OUT}")


@xs_app.command("final")
def xs_final_cmd(
    mois: Annotated[str, typer.Option(help="Mois du bloc final à lire, ex. 2025-12")],
    confirm: Annotated[
        bool, typer.Option("--confirm", help="Lecture demandée par l'utilisateur")
    ] = False,
    variante: Annotated[str | None, typer.Option(help="Variante inscrite (ex. funding)")] = None,
) -> None:
    """Lit UN mois du bloc final (dans l'ordre, une seule fois), modèle panel H-017."""
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_final

    try:
        xs_final.run_month(mois, confirm=confirm, variant=variante, progress=typer.echo)
    except FinalBlockLocked as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e


@xs_app.command("train")
def xs_train_cmd() -> None:
    """Entraîne et fige le modèle panel sur les données révélées (recherche + mois lus)."""
    from quant.reports import xs_train

    meta = xs_train.train()
    typer.echo(
        f"Modèle entraîné jusqu'au {meta['trained_until']} sur {meta['rows']} lignes "
        f"-> data/models/{xs_train.NAME}.pkl"
    )


@xs_app.command("decide")
def xs_decide_cmd() -> None:
    """Décision à blanc sur les données en direct : poids cibles, aucun ordre."""
    import pandas as pd

    from quant.data import xs_api
    from quant.reports import xs_train
    from quant.xs import live

    model, meta = xs_train.load()
    now = pd.Timestamp.now(tz="UTC")
    bars, fund = xs_api.fetch(xs_api.candidates(), now)
    d = live.decide(model, meta["design"], bars, fund, now)
    typer.echo(
        f"Barre {d.ts} : univers {d.universe}, {len(d.weights)} positions, "
        f"levier brut {d.weights.abs().sum():.2f}, net {d.weights.sum():+.3f}"
    )
    for sym, w in d.weights.sort_values().items():
        typer.echo(f"{sym:16} {w:+.4f}")


@xs_app.command("paper")
def xs_paper_cmd(
    courtier: Annotated[str, typer.Option(help="demo (compte démo Binance) ou sim")] = "demo",
    heures: Annotated[float | None, typer.Option(help="durée ; défaut : sans fin")] = None,
) -> None:
    """Paper trading du modèle panel : décision toutes les 8 h, limites puis marché."""
    import pandas as pd

    from quant.data import xs_api
    from quant.execution import broker as brk
    from quant.execution import xs_paper
    from quant.reports import xs_train

    model, meta = xs_train.load()
    if courtier == "demo":
        try:
            b: brk.Broker = brk.DemoBroker()
        except brk.BrokerError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from e
    else:
        b = brk.SimBroker(cash=1000.0)
    now = pd.Timestamp.now(tz="UTC")
    p = xs_paper.make(
        b,
        model,
        meta["design"],
        courtier == "sim",
        lambda t: xs_api.fetch(xs_api.candidates(), t),  # univers recalculé à chaque décision
        xs_api.last_prices,
        now,
    )
    typer.echo(f"Modèle entraîné jusqu'au {meta['trained_until']} ; journal data/paper/xs-*.jsonl")
    xs_paper.run(p, hours=heures)
    typer.echo(f"Arrêt : {len(p.events)} événements ({p.router.kill.reason or 'fin de durée'})")


@xs_app.command("rejouer")
def xs_replay_cmd(
    mois: Annotated[str, typer.Option(help="Mois DÉJÀ lu, ex. 2026-02")],
    variante: Annotated[str, typer.Option(help="Variante inscrite (ex. funding)")],
) -> None:
    """Diagnostic : rejoue une variante sur un mois déjà lu (hors score du bloc final)."""
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_final

    try:
        xs_final.replay_month(mois, variante, progress=typer.echo)
    except FinalBlockLocked as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e


@xs_app.command("comptant")
def xs_spot_cmd(
    top: Annotated[int, typer.Option(help="Contrats entrés au moins une fois dans ce top")] = 30,
    workers: Annotated[int, typer.Option(help="Téléchargements en parallèle")] = 8,
    jusqua: Annotated[
        str | None, typer.Option(help="Dernier mois inclus (AAAA-MM), bloc final lu compris")
    ] = None,
) -> None:
    """Barres 1 h du comptant des contrats du top N (jambe longue du carry, H-019)."""
    import pandas as pd

    from quant import settings
    from quant.data import xs_spot
    from quant.lab.split import final_block_start
    from quant.reports import xs_model

    end = final_block_start()
    months = None
    if jusqua:
        end = (pd.Period(jusqua, "M") + 1).to_timestamp().tz_localize("UTC")
        months = (settings.instruments().period.start, jusqua)
    _, mask, _ = xs_model.load_panel(top, end)
    done = xs_spot.ingest(
        list(mask.columns[mask.any()]), months=months, workers=workers, progress=typer.echo
    )
    typer.echo(f"{len(done)} paires comptant")


@xs_app.command("trimestriels")
def xs_quarterly_cmd(
    jusqua: Annotated[str, typer.Option(help="Dernier mois inclus (AAAA-MM)")] = "2025-12",
) -> None:
    """Barres 1 h des futures trimestriels BTC et ETH (moteur base, H-023)."""
    from quant.data import xs_quarterly

    done = xs_quarterly.ingest(last="261231", months=("2021-10", jusqua), progress=typer.echo)
    typer.echo(f"{len(done)} contrats trimestriels")


@xs_app.command("moteur")
def xs_engine_cmd(
    nom: Annotated[str, typer.Argument(help="tendance, carry ou portefeuille")],
    essais_hors_registre: Annotated[
        int, typer.Option(help="Essais comptés ailleurs ajoutés au N du DSR")
    ] = 0,
) -> None:
    """Moteur complémentaire au panel, sur la partie recherche seulement."""
    from quant.reports import xs_engines

    runs = {
        "tendance": xs_engines.run_trend,
        "carry": xs_engines.run_carry,
        "portefeuille": xs_engines.run_combo,
        "tendance-majeures": xs_engines.run_trend2,
        "base": xs_engines.run_basis,
        "tendance-forex": xs_engines.run_trend_fx,
        "ecart-funding": xs_engines.run_spread,
        "nouvelles-cotations": xs_engines.run_listings,
        "cotations-stop": xs_engines.run_listings_stop,
        "portefeuille-v2": xs_engines.run_combo2,
        "portefeuille-v3": xs_engines.run_combo3,
    }
    if nom not in runs:
        typer.echo(f"moteur inconnu ; choix : {', '.join(runs)}", err=True)
        raise typer.Exit(1)
    runs[nom](n_trials_extra=essais_hors_registre, progress=typer.echo)
    typer.echo(f"Rapport : {xs_engines.OUT}")


@xs_app.command("final-moteur")
def xs_final_engine_cmd(
    nom: Annotated[
        str, typer.Argument(help="portefeuille-v2 (H-026), portefeuille-v3 (H-032), cotations-stop")
    ],
    mois: Annotated[str, typer.Option(help="Mois du bloc final, ex. 2026-06")],
    confirm: Annotated[bool, typer.Option("--confirm", help="Demande explicite")] = False,
) -> None:
    """Bloc final d'H-026 ou d'H-031, un mois, dans l'ordre, une seule fois."""
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_engines

    if nom not in xs_engines.FINAL_ENGINES:
        typer.echo(f"inconnu ; choix : {', '.join(xs_engines.FINAL_ENGINES)}", err=True)
        raise typer.Exit(1)
    try:
        xs_engines.run_final_engine_month(nom, mois, confirm=confirm, progress=typer.echo)
    except FinalBlockLocked as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e


@xs_app.command("final-portefeuille")
def xs_final_portfolio_cmd(
    mois: Annotated[str, typer.Option(help="Mois du bloc final, ex. 2026-05")],
    confirm: Annotated[bool, typer.Option("--confirm", help="Demande explicite")] = False,
) -> None:
    """Bloc final du portefeuille H-020 (E1 + tendance + carry), un mois, une seule fois."""
    from quant.lab.final import FinalBlockLocked
    from quant.reports import xs_engines

    try:
        xs_engines.run_final_month(mois, confirm=confirm, progress=typer.echo)
    except (FinalBlockLocked, FileNotFoundError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
