"""FPL chip rules, availability, uplift estimates and play-now-or-wait advice.

Rules follow the official Premier League guide ("FPL basics explained: How to
use your chips") and the chip metadata served by the FPL bootstrap endpoint.
Everything here is pure and deterministic so it can be unit tested without a
database, model or network.
"""
from __future__ import annotations

from itertools import product
from typing import Any, Iterable, Mapping

import pandas as pd

from squad_optimizer import select_best_advisor_side

CHIPS = ('wildcard', 'free_hit', 'bench_boost', 'triple_captain')
FIRST_HALF_LAST_GW = 19      # the first set of chips expires at the GW19 deadline
LAST_GW = 38
MAX_PLAYERS_PER_TEAM = 3

# Names used by the official FPL API, mapped to the names this app stores.
OFFICIAL_CHIP_NAMES = {
    'wildcard': 'wildcard',
    'freehit': 'free_hit',
    'free_hit': 'free_hit',
    'bboost': 'bench_boost',
    'bench_boost': 'bench_boost',
    '3xc': 'triple_captain',
    'triple_captain': 'triple_captain',
}

CHIP_RULES: dict[str, dict[str, Any]] = {
    'wildcard': {
        'label': 'Wildcard',
        'summary': 'Make as many transfers as you like this Gameweek, all free, and keep the new squad.',
        'first_gameweek': 2,
        'cancellable': False,
        'best_for': 'Rebuilding a squad that has injuries, suspensions or players who stopped playing, '
                    'or targeting a run of good fixtures. It is a long-term reset.',
        'rules': [
            'Every transfer that Gameweek is free, including ones you already made.',
            'It cannot be played in Gameweek 1 and cannot be cancelled once played.',
            'You keep your banked free transfers.',
        ],
    },
    'free_hit': {
        'label': 'Free Hit',
        'summary': 'Make unlimited free transfers for one Gameweek only. At the next deadline your '
                   'squad goes back to how it was.',
        'first_gameweek': 2,
        'cancellable': False,
        'best_for': 'Blank Gameweeks, when many of your players have no match, or a one-off '
                    'week with a great set of fixtures.',
        'rules': [
            'The squad is restored at the next deadline, so nothing is permanent.',
            'It cannot be played in Gameweek 1 and cannot be cancelled once confirmed.',
            'It cannot be used in both Gameweek 19 and Gameweek 20.',
            'You keep your banked free transfers.',
        ],
    },
    'bench_boost': {
        'label': 'Bench Boost',
        'summary': 'The points scored by your four bench players count as well as your starting XI.',
        'first_gameweek': 1,
        'cancellable': True,
        'best_for': 'Double Gameweeks, or straight after a Wildcard when all 15 players are strong starters.',
        'rules': [
            'All 15 squad players score for you that Gameweek.',
            'It is set on the Pick Team page and can be cancelled any time before the deadline.',
        ],
    },
    'triple_captain': {
        'label': 'Triple Captain',
        'summary': 'Your captain scores three times their points instead of two.',
        'first_gameweek': 1,
        'cancellable': True,
        'best_for': 'A premium player with a very good fixture, or a double Gameweek.',
        'rules': [
            'It adds one extra copy of your captain\'s points on top of the usual double.',
            'If your captain does not play, the vice-captain takes the multiplier.',
            'It is set on the Pick Team page and can be cancelled any time before the deadline.',
        ],
    },
}

GENERAL_RULES = [
    'You get eight chips a season: each of the four chips twice, once in each half.',
    'The first set must be played by the Gameweek 19 deadline and cannot be carried over. '
    'The second set is for Gameweek 20 onwards.',
    'Only one chip can be played in any Gameweek.',
    'Transfer hits (4 points each) apply in normal weeks. Wildcard and Free Hit weeks have no hits.',
]


class ChipRuleError(ValueError):
    """A chip cannot be played under the official rules."""


def normalise_chip(name: str | None) -> str | None:
    """Return this app's chip name for an official or app chip name."""
    if name is None or str(name).strip() == '':
        return None
    return OFFICIAL_CHIP_NAMES.get(str(name).strip().lower())


def half_of(game_week: int) -> int:
    return 1 if int(game_week) <= FIRST_HALF_LAST_GW else 2


def half_window(game_week: int) -> tuple[int, int]:
    """First and last Gameweek of the half that contains ``game_week``."""
    return (1, FIRST_HALF_LAST_GW) if half_of(game_week) == 1 else (FIRST_HALF_LAST_GW + 1, LAST_GW)


def used_gameweeks(state: Mapping[str, Any], chip: str) -> list[int]:
    chip_state = (state.get('chips') or {}).get(chip) or {}
    return sorted({int(gw) for gw in chip_state.get('used_gameweeks', [])})


def check_chip_playable(state: Mapping[str, Any], chip: str, game_week: int) -> None:
    """Raise ChipRuleError unless ``chip`` may be played in ``game_week``."""
    if chip not in CHIPS:
        raise ChipRuleError(f'Unknown chip: {chip}.')
    label = CHIP_RULES[chip]['label']
    game_week = int(game_week)
    if game_week < 1 or game_week > LAST_GW:
        raise ChipRuleError(f'Gameweek {game_week} is outside the season.')
    first = CHIP_RULES[chip]['first_gameweek']
    if game_week < first:
        raise ChipRuleError(f'{label} cannot be played in Gameweek {game_week}.')

    for other in CHIPS:
        if other != chip and game_week in used_gameweeks(state, other):
            raise ChipRuleError(
                f'Only one chip can be played in a Gameweek: '
                f'{CHIP_RULES[other]["label"]} is already used in Gameweek {game_week}.'
            )

    first_gw, last_gw = half_window(game_week)
    earlier = [
        gw for gw in used_gameweeks(state, chip)
        if first_gw <= gw <= last_gw and gw != game_week
    ]
    if earlier:
        half = 'first' if half_of(game_week) == 1 else 'second'
        raise ChipRuleError(
            f'{label} was already used in Gameweek {earlier[0]} (the {half} half of the season).'
        )

    if chip == 'free_hit':
        neighbour = FIRST_HALF_LAST_GW + 1 if game_week == FIRST_HALF_LAST_GW else (
            FIRST_HALF_LAST_GW if game_week == FIRST_HALF_LAST_GW + 1 else None
        )
        if neighbour is not None and neighbour in used_gameweeks(state, chip):
            raise ChipRuleError('Free Hit cannot be used in both Gameweek 19 and Gameweek 20.')


def chip_availability(
    state: Mapping[str, Any],
    game_week: int,
    deadlines: Mapping[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Per-chip status for the half of the season that contains ``game_week``."""
    game_week = int(game_week)
    first_gw, last_gw = half_window(game_week)
    rows = []
    for chip in CHIPS:
        used = [gw for gw in used_gameweeks(state, chip) if first_gw <= gw <= last_gw]
        reason = ''
        available = not used
        if used:
            reason = f'Already used in Gameweek {used[0]} this half.'
        else:
            try:
                check_chip_playable(state, chip, game_week)
            except ChipRuleError as error:
                available, reason = False, str(error)
        rows.append({
            'chip': chip,
            'label': CHIP_RULES[chip]['label'],
            'available': available,
            'reason': reason,
            'half': half_of(game_week),
            'window_first_gw': first_gw,
            'window_last_gw': last_gw,
            'gameweeks_left': max(0, last_gw - game_week + 1),
            'used_gameweek': used[0] if used else None,
            'window_deadline': (deadlines or {}).get(last_gw),
            'expires_with_window': True,
        })
    return rows


# ---------------------------------------------------------------------------
# Expected points from a forecast
# ---------------------------------------------------------------------------

def optimal_lineup(squad: pd.DataFrame, column: str = 'predicted_points') -> dict[str, Any]:
    """Pick the legal XI, bench order and captains that maximise forecast points.

    Formation limits are 1 GK, 3-5 DEF, 2-5 MID and 1-3 FWD. The bench is the
    spare goalkeeper first, then the remaining outfielders by forecast.
    """
    frame = squad.drop_duplicates('id')
    by_position = {
        position: frame[frame['element_type'] == position].sort_values(
            [column, 'id'], ascending=[False, True]
        )
        for position in ('GK', 'DEF', 'MID', 'FWD')
    }
    if len(by_position['GK']) < 1:
        raise ValueError('A squad needs at least one goalkeeper.')
    tops = {
        position: [float(value) for value in group[column]]
        for position, group in by_position.items()
    }
    best_total, best_formation = None, None
    for defenders, midfielders, forwards in product(range(3, 6), range(2, 6), range(1, 4)):
        if defenders + midfielders + forwards != 10:
            continue
        if (
            defenders > len(tops['DEF']) or midfielders > len(tops['MID'])
            or forwards > len(tops['FWD'])
        ):
            continue
        total = (
            tops['GK'][0] + sum(tops['DEF'][:defenders])
            + sum(tops['MID'][:midfielders]) + sum(tops['FWD'][:forwards])
        )
        if best_total is None or total > best_total + 1e-12:
            best_total, best_formation = total, (defenders, midfielders, forwards)
    if best_formation is None:
        raise ValueError('The squad cannot form a legal starting XI.')

    defenders, midfielders, forwards = best_formation
    starters = (
        by_position['GK'].head(1).to_dict('records')
        + by_position['DEF'].head(defenders).to_dict('records')
        + by_position['MID'].head(midfielders).to_dict('records')
        + by_position['FWD'].head(forwards).to_dict('records')
    )
    starter_ids = [int(row['id']) for row in starters]
    bench_rows = frame[~frame['id'].astype(int).isin(starter_ids)]
    spare_goalkeepers = bench_rows[bench_rows['element_type'] == 'GK']
    outfield = bench_rows[bench_rows['element_type'] != 'GK'].sort_values(
        [column, 'id'], ascending=[False, True]
    )
    bench = pd.concat([spare_goalkeepers, outfield])
    ranked = sorted(starters, key=lambda row: (-float(row[column]), int(row['id'])))
    captain, vice_captain = int(ranked[0]['id']), int(ranked[1]['id'])
    points = {int(row['id']): float(row[column]) for row in frame.to_dict('records')}
    return {
        'starters': starter_ids,
        'bench': [int(player_id) for player_id in bench['id']],
        'captain': captain,
        'vice_captain': vice_captain,
        'formation': f'{defenders}-{midfielders}-{forwards}',
        'xi_points': round(sum(points[player_id] for player_id in starter_ids), 4),
        'bench_points': round(sum(points[int(player_id)] for player_id in bench['id']), 4),
        'captain_points': round(points[captain], 4),
    }


def expected_points(lineup: Mapping[str, Any], points: Mapping[int, float], chip: str | None = None) -> float:
    """Expected Gameweek points for a lineup under an optional chip."""
    total = sum(points.get(int(player_id), 0.0) for player_id in lineup['starters'])
    multiplier = 3 if chip == 'triple_captain' else 2
    total += (multiplier - 1) * points.get(int(lineup['captain']), 0.0)
    if chip == 'bench_boost':
        total += sum(points.get(int(player_id), 0.0) for player_id in lineup['bench'])
    return float(total)


def forecast_points(frame: pd.DataFrame, column: str = 'predicted_points') -> dict[int, float]:
    return {int(row['id']): float(row[column]) for row in frame.drop_duplicates('id').to_dict('records')}


def bench_boost_forecast(squad: pd.DataFrame) -> dict[str, Any]:
    lineup = optimal_lineup(squad)
    return {'forecast': lineup['bench_points'], 'lineup': lineup}


def triple_captain_forecast(squad: pd.DataFrame) -> dict[str, Any]:
    lineup = optimal_lineup(squad)
    return {'forecast': lineup['captain_points'], 'lineup': lineup}


def free_hit_forecast(
    squad: pd.DataFrame,
    pool: pd.DataFrame,
    budget: int,
    max_per_team: int = MAX_PLAYERS_PER_TEAM,
) -> dict[str, Any]:
    """Forecast points gained by rebuilding the whole 15 for one Gameweek.

    ``budget`` is the squad's selling value plus bank, in tenths of a million.
    The gap is measured against the current squad's own best lineup, so a
    Gameweek's normal free transfers are not credited to the chip.
    """
    base_lineup = optimal_lineup(squad)
    base_points = forecast_points(squad)
    baseline = expected_points(base_lineup, base_points)
    best_squad, _ = select_best_advisor_side(pool, max_per_team=max_per_team, max_spend=int(budget))
    best_lineup = optimal_lineup(best_squad)
    best = expected_points(best_lineup, forecast_points(best_squad))
    owned = set(squad['id'].astype(int))
    chosen = set(best_squad['id'].astype(int))
    names = {
        int(row['id']): f"{row.get('first_name', '')} {row.get('second_name', '')}".strip()
        for row in pd.concat([squad, best_squad]).to_dict('records')
    }
    return {
        'forecast_gap': round(best - baseline, 4),
        'baseline_points': round(baseline, 4),
        'best_points': round(best, 4),
        'squad': best_squad,
        'lineup': best_lineup,
        'players_out': [names[player_id] for player_id in sorted(owned - chosen)],
        'players_in': [names[player_id] for player_id in sorted(chosen - owned)],
    }


# ---------------------------------------------------------------------------
# What previous Gameweeks say: calibration and the play-now-or-wait rule
# ---------------------------------------------------------------------------

WILDCARD_HORIZON = 4          # Gameweeks a Wildcard squad is followed in the backtest
MIN_HISTORY = 5               # Gameweeks needed before history can drive advice
CALIBRATION_CAPS = {'bench_boost': 2.0, 'triple_captain': 2.0, 'free_hit': 1.0, 'wildcard': float(WILDCARD_HORIZON)}
UNCALIBRATED = {'bench_boost': 1.0, 'triple_captain': 1.0, 'free_hit': 0.5, 'wildcard': 1.0}


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summarise_history(records: list[Mapping[str, Any]], horizon: int = WILDCARD_HORIZON) -> dict[str, dict[str, Any]]:
    """Turn backtest records into, per chip, the realised uplifts and a forecast bias.

    ``kappa`` is realised uplift divided by forecast uplift over the same
    Gameweeks. A value below one means forecasts of this chip were optimistic.
    """
    summary: dict[str, dict[str, Any]] = {}
    series = {
        'bench_boost': [(r['gw'], r['bb']['forecast'], r['bb']['realized']) for r in records if r.get('bb')],
        'triple_captain': [(r['gw'], r['tc']['forecast'], r['tc']['realized']) for r in records if r.get('tc')],
        'free_hit': [(r['gw'], r['fh']['forecast_gap'], r['fh']['realized_gain']) for r in records if r.get('fh')],
        'wildcard': [
            (r['gw'], r['fh']['forecast_gap'], sum(r['wc']['gains']))
            for r in records
            if r.get('wc') and r.get('fh') and len(r['wc']['gains']) >= horizon
        ],
    }
    for chip, rows in series.items():
        gws = [row[0] for row in rows]
        forecasts = [float(row[1]) for row in rows]
        realised = [float(row[2]) for row in rows]
        calibrated = len(rows) >= MIN_HISTORY and sum(forecasts) > 0
        if calibrated:
            kappa = min(max(sum(realised) / sum(forecasts), 0.0), CALIBRATION_CAPS[chip])
        else:
            kappa = UNCALIBRATED[chip]
        summary[chip] = {
            'gameweeks': gws,
            'forecast': forecasts,
            'realized': realised,
            'n': len(rows),
            'mean_forecast': round(_mean(forecasts), 3),
            'mean_realized': round(_mean(realised), 3),
            'kappa': round(kappa, 3),
            'calibrated': calibrated,
        }
    return summary


def waiting_values(sample: list[float], horizon: int) -> list[float]:
    """Value of an unused chip with k Gameweeks left, played optimally.

    ``values[k] = E[max(X, values[k - 1])]`` over the historical sample ``X``,
    where an expired chip is worth 0. With ``n`` Gameweeks left including the
    current one, waiting is worth ``values[n - 1]``.
    """
    values = [0.0]
    for _ in range(max(0, int(horizon))):
        values.append(_mean(max(x, values[-1]) for x in sample))
    return values


def percentile_of(value: float, sample: list[float]) -> float:
    if not sample:
        return 0.0
    below = sum(1 for x in sample if x < value) + 0.5 * sum(1 for x in sample if x == value)
    return round(100.0 * below / len(sample), 1)


def recommend(
    chip: str,
    availability: Mapping[str, Any],
    estimate: float,
    sample: list[float],
    schedule: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Say whether now is a good time to play ``chip``.

    ``sample`` holds what the calibrated estimate was in earlier Gameweeks and
    stands in for what later Gameweeks might offer. Play now when this
    Gameweek's estimate is at least what waiting is expected to be worth. A
    double Gameweek (Bench Boost, Triple Captain) or blank Gameweek (Free Hit)
    later in the window is flagged, because history made of normal weeks
    understates those.
    """
    label = CHIP_RULES[chip]['label']
    left = int(availability.get('gameweeks_left', 0))
    base = {'chip': chip, 'label': label, 'estimate': round(float(estimate), 2), 'gameweeks_left': left}
    if not availability.get('available'):
        return {**base, 'verdict': 'unavailable', 'headline': 'Not available',
                'reasons': [availability.get('reason') or 'This chip cannot be played now.']}
    reasons: list[str] = []
    deadline_gw = int(availability['window_last_gw'])
    if len(sample) < MIN_HISTORY:
        return {**base, 'verdict': 'no_data', 'headline': 'Not enough history yet',
                'reasons': [f'Only {len(sample)} completed Gameweeks to learn from; {MIN_HISTORY} are needed.',
                            f'Use the estimate as a guide and remember the deadline is the end of Gameweek {deadline_gw}.']}

    wait_values = waiting_values(sample, max(left - 1, 0))
    wait_value = wait_values[-1]
    better = sum(1 for x in sample if x > estimate) / len(sample)
    p_better_later = 1.0 - (1.0 - better) ** max(left - 1, 0)
    base.update({
        'wait_value': round(wait_value, 2),
        'percentile': percentile_of(estimate, sample),
        'p_better_later': round(p_better_later, 3),
        'history_mean': round(_mean(sample), 2),
        'history_best': round(max(sample), 2),
        'samples': len(sample),
    })

    if left <= 1:
        reasons.append(f'This is the last Gameweek of the window (the first set expires at the GW{deadline_gw} deadline).')
        reasons.append('An unused chip is lost, so use it now unless you would rather not.')
        return {**base, 'verdict': 'last_chance', 'headline': 'Use it now or lose it', 'reasons': reasons}

    future_double = list((schedule or {}).get('future_doubles', []))
    future_blank = list((schedule or {}).get('future_blanks', []))
    if chip in ('bench_boost', 'triple_captain') and future_double:
        reasons.append(f'A double Gameweek arrives in GW{future_double[0]}, when this chip usually gains more than in a normal week.')
        return {**base, 'verdict': 'wait', 'headline': 'Wait for the double Gameweek', 'reasons': reasons}
    if chip == 'free_hit' and future_blank:
        reasons.append(f'A blank Gameweek arrives in GW{future_blank[0]}, which is what Free Hit is made for.')
        return {**base, 'verdict': 'wait', 'headline': 'Save it for the blank Gameweek', 'reasons': reasons}

    reasons.append(
        f'Estimated gain this Gameweek is {estimate:.1f} points. In the {len(sample)} previous Gameweeks the same kind of '
        f'estimate was typically {base["history_mean"]:.1f} and at best {base["history_best"]:.1f}, so this one beats '
        f'{base["percentile"]:.0f}% of them.'
    )
    reasons.append(
        f'With {left - 1} more Gameweek{"s" if left - 1 != 1 else ""} before the GW{deadline_gw} deadline, '
        f'waiting is worth about {wait_value:.1f} points.'
    )
    if estimate > 0 and estimate >= wait_value:
        return {**base, 'verdict': 'play_now', 'headline': 'Good time to play it', 'reasons': reasons}
    if estimate <= 0:
        reasons.append('The estimate shows no gain this week.')
    return {**base, 'verdict': 'wait', 'headline': 'Better to wait', 'reasons': reasons}


# ---------------------------------------------------------------------------
# Fixture schedule: double and blank Gameweeks
# ---------------------------------------------------------------------------

def schedule_flags(
    fixtures: Iterable[Mapping[str, Any]],
    first_gw: int,
    last_gw: int,
    min_teams: int = 4,
) -> dict[int, dict[str, Any]]:
    """Count teams with two fixtures or none in each Gameweek of a window."""
    per_gw: dict[int, dict[int, int]] = {}
    teams: set[int] = set()
    for fixture in fixtures:
        event = fixture.get('event')
        if event is None:
            continue
        for key in ('team_h', 'team_a'):
            team = int(fixture[key])
            teams.add(team)
            counts = per_gw.setdefault(int(event), {})
            counts[team] = counts.get(team, 0) + 1
    flags = {}
    for gw in range(int(first_gw), int(last_gw) + 1):
        counts = per_gw.get(gw, {})
        doubles = sorted(team for team, n in counts.items() if n >= 2)
        blanks = sorted(team for team in teams if counts.get(team, 0) == 0) if counts else []
        flags[gw] = {
            'double_teams': doubles,
            'blank_teams': blanks,
            'is_double': len(doubles) >= min_teams,
            'is_blank': len(blanks) >= min_teams,
        }
    return flags


def future_schedule(flags: Mapping[int, Mapping[str, Any]], from_gw: int) -> dict[str, list[int]]:
    """Double and blank Gameweeks strictly after ``from_gw``."""
    return {
        'future_doubles': [gw for gw, flag in sorted(flags.items()) if gw > from_gw and flag['is_double']],
        'future_blanks': [gw for gw, flag in sorted(flags.items()) if gw > from_gw and flag['is_blank']],
    }
