"""Combine the live forecast, the user's chip status and the backtest into per-chip advice."""
from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from chips import (
    CHIP_RULES,
    CHIPS,
    GENERAL_RULES,
    MIN_HISTORY,
    WILDCARD_HORIZON,
    bench_boost_forecast,
    chip_availability,
    free_hit_forecast,
    future_schedule,
    recommend,
    schedule_flags,
    summarise_history,
    triple_captain_forecast,
)


def static_rules() -> dict[str, Any]:
    """Plain-English rules, shown even before any model or history is loaded."""
    return {
        'general': GENERAL_RULES,
        'chips': [
            {'chip': chip, **{key: CHIP_RULES[chip][key] for key in ('label', 'summary', 'best_for', 'rules', 'cancellable')}}
            for chip in CHIPS
        ],
    }


def _name(row: Mapping[str, Any]) -> str:
    return f"{row.get('first_name', '')} {row.get('second_name', '')}".strip()


def build_chip_advice(
    squad: pd.DataFrame,
    pool: pd.DataFrame,
    budget: int,
    state: Mapping[str, Any],
    game_week: int,
    history: Mapping[str, Any] | None,
    deadlines: Mapping[int, str] | None = None,
    fixtures: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Estimate each chip's gain for ``game_week`` and say whether to play it now.

    ``squad`` is the user's 15 players after any recommended free transfers,
    scored for ``game_week``. ``pool`` is the eligible player pool the Free Hit
    and Wildcard squads are drawn from, and ``budget`` the squad's selling
    value plus bank in tenths of a million.
    """
    availability = {row['chip']: row for row in chip_availability(state, game_week, deadlines)}
    window = next(iter(availability.values()))
    flags = schedule_flags(fixtures or [], window['window_first_gw'], window['window_last_gw'])
    schedule = future_schedule(flags, game_week) if fixtures else {'future_doubles': [], 'future_blanks': []}

    benched = bench_boost_forecast(squad)
    captained = triple_captain_forecast(squad)
    rebuilt = free_hit_forecast(squad, pool, budget)
    names = {int(row['id']): _name(row) for row in squad.to_dict('records')}

    records = list((history or {}).get('records', []))
    summary = summarise_history(records, int((history or {}).get('wc_horizon', WILDCARD_HORIZON))) if records else {}
    forecasts = {
        'bench_boost': benched['forecast'],
        'triple_captain': captained['forecast'],
        'free_hit': rebuilt['forecast_gap'],
        'wildcard': rebuilt['forecast_gap'],
    }

    detail = {
        'bench_boost': {'players': [names[player_id] for player_id in benched['lineup']['bench']]},
        'triple_captain': {'captain': names[captained['lineup']['captain']]},
        'free_hit': {
            'players_out': rebuilt['players_out'],
            'players_in': rebuilt['players_in'],
            'baseline_points': rebuilt['baseline_points'],
            'best_points': rebuilt['best_points'],
        },
        'wildcard': {
            'players_out': rebuilt['players_out'],
            'players_in': rebuilt['players_in'],
            'horizon': int((history or {}).get('wc_horizon', WILDCARD_HORIZON)),
        },
    }

    chips = []
    for chip in CHIPS:
        chip_summary = summary.get(chip)
        kappa = chip_summary['kappa'] if chip_summary else 1.0
        # Waiting is judged against what the calibrated forecast would have said in earlier weeks:
        # at decision time only an estimate is visible, never the luck of the eventual result.
        sample = [float(value) * kappa for value in chip_summary['forecast']] if chip_summary else []
        estimate = forecasts[chip] * kappa
        advice = recommend(chip, availability[chip], estimate, sample, schedule)
        chips.append({
            **advice,
            'summary': CHIP_RULES[chip]['summary'],
            'best_for': CHIP_RULES[chip]['best_for'],
            'rules': CHIP_RULES[chip]['rules'],
            'availability': availability[chip],
            'forecast': round(float(forecasts[chip]), 2),
            'kappa': kappa,
            'calibrated': bool(chip_summary and chip_summary['calibrated']),
            'detail': detail[chip],
            'history': (
                {
                    'gameweeks': chip_summary['gameweeks'],
                    'realized': chip_summary['realized'],
                    'forecast': chip_summary['forecast'],
                    'mean_realized': chip_summary['mean_realized'],
                    'mean_forecast': chip_summary['mean_forecast'],
                    'n': chip_summary['n'],
                } if chip_summary else None
            ),
        })

    return {
        'game_week': int(game_week),
        'window': {
            'first_gw': window['window_first_gw'],
            'last_gw': window['window_last_gw'],
            'half': window['half'],
            'deadline': window['window_deadline'],
            'gameweeks_left': window['gameweeks_left'],
        },
        'chips': chips,
        'schedule': {
            'known': bool(fixtures),
            'double_gameweeks': [gw for gw, flag in flags.items() if flag['is_double']],
            'blank_gameweeks': [gw for gw, flag in flags.items() if flag['is_blank']],
        },
        'history': (
            {
                'through_gw': history.get('through_gw'),
                'created_at': history.get('created_at'),
                'gameweeks': len(records),
                'replay': history.get('replay'),
                'notes': history.get('notes', []),
                'recipe': history.get('recipe'),
            } if history else None
        ),
        'min_history': MIN_HISTORY,
    }
