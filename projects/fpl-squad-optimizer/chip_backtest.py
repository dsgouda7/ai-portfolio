"""Walk-forward chip backtest: what each chip would really have fetched, GW by GW.

For every completed Gameweek of the synced FPL entry the backtest

1. retrains the app's XGBoost recipe using only rows from *earlier* Gameweeks,
2. forecasts that Gameweek, exactly as the live app would have before the deadline,
3. plays each chip using those forecasts, and
4. scores the result with the real points that were scored.

The realised uplifts are the "previous matchday performance" that the chip
advisor compares the current Gameweek against. This is a model-managed
replay of the user's actual squads, not a claim about what the user would have
done. Features come from the app's shifted feature cache, not frozen deadline
snapshots, so injury news is not reproduced.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from chips import (
    MAX_PLAYERS_PER_TEAM,
    WILDCARD_HORIZON,
    expected_points,
    forecast_points,
    optimal_lineup,
)
from performance_reviewer import score_saved_squad
from squad_optimizer import select_best_advisor_side

BACKTEST_VERSION = 1
RECIPE = 'xgboost-walk-forward-v1'
POSITIONS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}


def backtest_directory() -> Path:
    configured = os.environ.get('FPL_CHIP_DIR')
    root = Path(__file__).resolve().parent
    return Path(configured) if configured else root / 'simulations' / 'results' / 'chip-backtests'


def backtest_path(season: str, entry_id: int, directory: Path | None = None) -> Path:
    safe_season = ''.join(ch for ch in str(season) if ch.isalnum() or ch in '-_')
    return (directory or backtest_directory()) / f'chips-{safe_season}-entry{int(entry_id)}.json'


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def latest_entry_id(database: str | Path) -> int | None:
    """The most recently synced FPL entry, or None if no entry has been imported."""
    with closing(sqlite3.connect(str(database))) as connection:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fpl_entry_sync'"
        ).fetchone()
        if not exists:
            return None
        row = connection.execute(
            'SELECT entry_id FROM fpl_entry_sync ORDER BY synced_at DESC LIMIT 1'
        ).fetchone()
    return int(row[0]) if row else None


def load_entry(database: str | Path, entry_id: int | None = None) -> dict[str, Any] | None:
    """Load the synced FPL entry's per-Gameweek squads, or None if none is synced."""
    with closing(sqlite3.connect(str(database))) as connection:
        connection.row_factory = sqlite3.Row
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'fpl_entry_sync', 'fpl_entry_gameweeks', 'fpl_entry_picks'} <= tables:
            return None
        if entry_id is None:
            row = connection.execute(
                'SELECT entry_id FROM fpl_entry_sync ORDER BY synced_at DESC LIMIT 1'
            ).fetchone()
            if row is None:
                return None
            entry_id = int(row['entry_id'])
        gameweeks = {
            int(row['event']): dict(row) for row in connection.execute(
                'SELECT * FROM fpl_entry_gameweeks WHERE entry_id = ? ORDER BY event', (entry_id,)
            )
        }
        picks: dict[int, list[dict[str, Any]]] = {}
        for row in connection.execute(
            'SELECT * FROM fpl_entry_picks WHERE entry_id = ? ORDER BY event, pick_position', (entry_id,)
        ):
            picks.setdefault(int(row['event']), []).append(dict(row))
        players = {
            int(row['id']): dict(row) for row in connection.execute(
                'SELECT id, first_name, second_name, element_type, team FROM players_raw'
            )
        }
    if not gameweeks:
        return None
    return {'entry_id': int(entry_id), 'gameweeks': gameweeks, 'picks': picks, 'players': players}


def user_squads(entry: Mapping[str, Any], prices: Mapping[int, Mapping[int, int]]) -> dict[int, dict[str, Any]]:
    """Each Gameweek's real squad, with its budget and the lineup actually chosen."""
    squads: dict[int, dict[str, Any]] = {}
    for gw, picks in entry['picks'].items():
        if len(picks) != 15 or gw not in entry['gameweeks']:
            continue
        players = []
        for pick in picks:
            meta = entry['players'].get(int(pick['player_id']))
            if meta is None:
                break
            players.append({
                'id': int(pick['player_id']),
                'first_name': str(meta.get('first_name') or ''),
                'second_name': str(meta.get('second_name') or ''),
                'element_type': POSITIONS[int(meta['element_type'])],
                'team': int(meta.get('team') or 0),
                'value': int((prices.get(gw) or {}).get(int(pick['player_id']), 0)),
            })
        if len(players) != 15:
            continue
        ordered = sorted(picks, key=lambda row: int(row['pick_position']))
        captain = next((int(p['player_id']) for p in ordered if p['is_captain']), None)
        vice = next((int(p['player_id']) for p in ordered if p['is_vice_captain']), None)
        if captain is None or vice is None:
            continue
        row = entry['gameweeks'][gw]
        squads[gw] = {
            'players': players,
            'budget': int(row['squad_value'] or 0) + int(row['bank'] or 0),
            'official_points': int(row['points'] or 0),
            'official_lineup': {
                'starters': [int(p['player_id']) for p in ordered[:11]],
                'bench': [int(p['player_id']) for p in ordered[11:]],
                'captain': captain,
                'vice_captain': vice,
            },
        }
    return squads


def actual_points(all_data: pd.DataFrame, internal_index: int) -> dict[int, dict[str, Any]]:
    rows = all_data[all_data['Game_Week'] == internal_index]
    grouped = rows.groupby('id').agg(points=('target', 'sum'), minutes=('minutes', 'sum'))
    return {
        int(player_id): {
            'points': int(row['points'] or 0),
            'minutes': int(row['minutes'] or 0),
            'played': int(row['minutes'] or 0) > 0,
        }
        for player_id, row in grouped.iterrows()
    }


def forecast_gameweek(all_data: pd.DataFrame, models: Mapping[str, Any], internal_index: int) -> pd.DataFrame:
    """One forecast row per player for an internal Gameweek index (fixtures summed)."""
    from utils import POS_FEATURES, apply_market_value_weighting

    rows = all_data[all_data['Game_Week'] == internal_index]
    parts = []
    for position, model in models.items():
        players = rows[rows['element_type'] == position].copy()
        if players.empty:
            continue
        inputs = players[POS_FEATURES[position]].apply(pd.to_numeric, errors='coerce')
        players['predicted_points'] = model.predict(inputs)
        parts.append(players)
    if not parts:
        return pd.DataFrame(columns=['id', 'element_type', 'team', 'value', 'predicted_points'])
    scored = apply_market_value_weighting(pd.concat(parts, ignore_index=True))
    totals = scored.groupby('id')['predicted_points'].sum()
    first = scored.drop_duplicates('id').set_index('id')
    pool = first[['element_type', 'team', 'value', 'first_name', 'second_name']].copy()
    pool['predicted_points'] = totals
    return pool.reset_index()


# ---------------------------------------------------------------------------
# Scoring one Gameweek under each chip
# ---------------------------------------------------------------------------

def _score(players: list[Mapping[str, Any]], lineup: Mapping[str, Any], actuals: Mapping[int, Any], chip: str | None = None) -> int:
    state = {
        'players': [
            {'id': p['id'], 'first_name': p['first_name'], 'second_name': p['second_name'], 'position': p['element_type']}
            for p in players
        ],
        'lineup': lineup,
        'active_chip': chip,
        'transfer_points_cost': 0,
    }
    return int(score_saved_squad(state, actuals)['total_points'])


def _forecast_frame(players: list[Mapping[str, Any]], pool: pd.DataFrame) -> pd.DataFrame:
    predicted = forecast_points(pool) if len(pool) else {}
    frame = pd.DataFrame(players)
    frame['predicted_points'] = frame['id'].map(lambda player_id: predicted.get(int(player_id), 0.0))
    return frame


def evaluate_gameweek(
    gw: int,
    forecasts: Mapping[int, pd.DataFrame],
    actuals: Mapping[int, Mapping[int, Any]],
    squads: Mapping[int, Mapping[str, Any]],
    horizon: int = WILDCARD_HORIZON,
    solver: Callable[..., tuple[pd.DataFrame, dict]] = select_best_advisor_side,
) -> dict[str, Any]:
    """Forecast and realised uplift of every chip in one completed Gameweek."""
    pool, squad = forecasts[gw], squads[gw]
    own = _forecast_frame(squad['players'], pool)
    lineup = optimal_lineup(own)
    own_points = forecast_points(own)
    baseline_forecast = expected_points(lineup, own_points)
    base_realised = _score(squad['players'], lineup, actuals[gw])

    bench_boost = {
        'forecast': round(lineup['bench_points'], 3),
        'realized': _score(squad['players'], lineup, actuals[gw], 'bench_boost') - base_realised,
    }
    triple_captain = {
        'forecast': round(lineup['captain_points'], 3),
        'realized': _score(squad['players'], lineup, actuals[gw], 'triple_captain') - base_realised,
    }

    best_squad, _ = solver(pool, max_per_team=MAX_PLAYERS_PER_TEAM, max_spend=int(squad['budget']))
    best_players = best_squad.to_dict('records')
    best_lineup = optimal_lineup(best_squad)
    best_forecast = expected_points(best_lineup, forecast_points(best_squad))
    free_hit = {
        'forecast_gap': round(best_forecast - baseline_forecast, 3),
        'realized_gain': _score(best_players, best_lineup, actuals[gw]) - base_realised,
    }

    gains = []
    for lag in range(horizon):
        later = gw + lag
        if later not in forecasts or later not in actuals or later not in squads:
            break
        kept = _forecast_frame(best_players, forecasts[later])
        kept_score = _score(best_players, optimal_lineup(kept), actuals[later])
        mine = _forecast_frame(squads[later]['players'], forecasts[later])
        mine_score = _score(squads[later]['players'], optimal_lineup(mine), actuals[later])
        gains.append(kept_score - mine_score)

    return {
        'gw': int(gw),
        'user_points': int(squad['official_points']),
        'model_points': int(base_realised),
        'bb': bench_boost,
        'tc': triple_captain,
        'fh': free_hit,
        'wc': {'gains': gains},
    }


def compute_records(
    forecasts: Mapping[int, pd.DataFrame],
    actuals: Mapping[int, Mapping[int, Any]],
    squads: Mapping[int, Mapping[str, Any]],
    horizon: int = WILDCARD_HORIZON,
    solver: Callable[..., tuple[pd.DataFrame, dict]] = select_best_advisor_side,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    weeks = sorted(set(forecasts) & set(actuals) & set(squads))
    records = []
    for done, gw in enumerate(weeks, start=1):
        records.append(evaluate_gameweek(gw, forecasts, actuals, squads, horizon, solver))
        if progress:
            progress(done, len(weeks), f'GW{gw}: scored every chip')
    return records


def replay_check(squads: Mapping[int, Mapping[str, Any]], actuals: Mapping[int, Mapping[int, Any]]) -> dict[str, Any]:
    """Re-score the user's real lineups from our data and compare with the official totals."""
    diffs = {}
    for gw, squad in squads.items():
        if gw not in actuals:
            continue
        diffs[gw] = _score(squad['players'], squad['official_lineup'], actuals[gw]) - squad['official_points']
    exact = sum(1 for diff in diffs.values() if diff == 0)
    return {
        'gameweeks': len(diffs),
        'exact': exact,
        'max_abs_diff': max((abs(diff) for diff in diffs.values()), default=0),
        'differences': {str(gw): diff for gw, diff in sorted(diffs.items()) if diff},
    }


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def run_chip_backtest(
    database: str | Path,
    all_data: pd.DataFrame,
    runtime: Mapping[str, Any],
    entry_id: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    horizon: int = WILDCARD_HORIZON,
) -> dict[str, Any]:
    """Run the whole walk-forward backtest for the synced entry."""
    from train.trainer import train_models

    entry = load_entry(database, entry_id)
    if entry is None:
        raise ValueError('No synchronized FPL entry. Import your team on the main page first.')
    offset = int(runtime['completed_internal_index']) - int(runtime['latest_completed_game_week'])
    latest = int(runtime['latest_completed_game_week'])

    prices: dict[int, dict[int, int]] = {}
    for gw in entry['picks']:
        rows = all_data[all_data['Game_Week'] == offset + gw].drop_duplicates('id')
        prices[gw] = {int(row['id']): int(row['value']) for row in rows[['id', 'value']].to_dict('records')}
    squads = {gw: squad for gw, squad in user_squads(entry, prices).items() if gw <= latest}
    weeks = sorted(gw for gw in squads if (all_data['Game_Week'] == offset + gw).any())
    if len(weeks) < 2:
        raise ValueError('The synced entry has too few completed Gameweeks to backtest.')

    total_steps = len(weeks) * 2
    forecasts: dict[int, pd.DataFrame] = {}
    actuals: dict[int, dict[int, Any]] = {}
    for step, gw in enumerate(weeks, start=1):
        with contextlib.redirect_stdout(io.StringIO()):
            models, _ = train_models(all_data, offset + gw - 1)
        forecasts[gw] = forecast_gameweek(all_data, models, offset + gw)
        actuals[gw] = actual_points(all_data, offset + gw)
        if progress:
            progress(step, total_steps, f'GW{gw}: trained on earlier Gameweeks only')

    squads = {gw: squads[gw] for gw in weeks}
    records = compute_records(
        forecasts, actuals, squads, horizon,
        progress=(lambda done, total, message: progress(len(weeks) + done, total_steps, message)) if progress else None,
    )
    return {
        'version': BACKTEST_VERSION,
        'recipe': RECIPE,
        'season': str(runtime['season']),
        'entry_id': entry['entry_id'],
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'through_gw': max(weeks),
        'wc_horizon': int(horizon),
        'records': records,
        'replay': replay_check(squads, actuals),
        'notes': [
            'Model-managed replay of your real squads: the model picks lineups, captains, Free Hit and Wildcard squads.',
            'Each Gameweek is forecast by a model trained only on earlier Gameweeks.',
            'Features come from the shifted feature cache, not frozen pre-deadline snapshots, so injury news is not reproduced.',
        ],
    }


def save_backtest(history: Mapping[str, Any], directory: Path | None = None) -> Path:
    path = backtest_path(history['season'], history['entry_id'], directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(history, indent=2), encoding='utf-8')
    temporary.replace(path)
    return path


def load_backtest(season: str, entry_id: int, directory: Path | None = None) -> dict[str, Any] | None:
    path = backtest_path(season, entry_id, directory)
    if not path.exists():
        return None
    try:
        history = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return history if history.get('version') == BACKTEST_VERSION else None


def is_current(history: Mapping[str, Any] | None, latest_completed_gw: int) -> bool:
    """A saved backtest is current once it covers the latest completed Gameweek."""
    return bool(history) and int(history.get('through_gw', 0)) >= int(latest_completed_gw)
