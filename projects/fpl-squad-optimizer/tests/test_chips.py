import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

import chips
from chips import (
    CHIPS,
    ChipRuleError,
    bench_boost_forecast,
    check_chip_playable,
    chip_availability,
    expected_points,
    free_hit_forecast,
    optimal_lineup,
    percentile_of,
    recommend,
    schedule_flags,
    future_schedule,
    summarise_history,
    triple_captain_forecast,
    waiting_values,
)
from squad_state import CHIPS as STATE_CHIPS, SquadValidationError, set_chip


def fresh_chips():
    return {chip: {'remaining': 2, 'used_gameweeks': []} for chip in CHIPS}


def make_squad(forecasts=None):
    """15 players: ids 1-2 GK, 3-7 DEF, 8-12 MID, 13-15 FWD, with forecast points."""
    layout = [('GK', 2), ('DEF', 5), ('MID', 5), ('FWD', 3)]
    defaults = {1: 4.0, 2: 1.0, 3: 5.0, 4: 4.5, 5: 4.0, 6: 3.0, 7: 1.5, 8: 7.0, 9: 5.0,
                10: 4.0, 11: 2.5, 12: 1.0, 13: 8.0, 14: 3.5, 15: 1.2}
    defaults.update(forecasts or {})
    rows, player_id = [], 1
    for position, count in layout:
        for _ in range(count):
            rows.append({
                'id': player_id, 'first_name': position, 'second_name': str(player_id),
                'element_type': position, 'team': player_id, 'value': 50,
                'predicted_points': defaults[player_id],
            })
            player_id += 1
    return pd.DataFrame(rows)


class RuleTests(unittest.TestCase):
    def test_chip_names_match_the_squad_state(self):
        self.assertEqual(tuple(CHIPS), tuple(STATE_CHIPS))

    def test_official_chip_names_are_translated(self):
        self.assertEqual(chips.normalise_chip('3xc'), 'triple_captain')
        self.assertEqual(chips.normalise_chip('bboost'), 'bench_boost')
        self.assertEqual(chips.normalise_chip('freehit'), 'free_hit')
        self.assertIsNone(chips.normalise_chip(None))
        self.assertIsNone(chips.normalise_chip('assistant_manager'))

    def test_halves_and_windows(self):
        self.assertEqual((chips.half_of(19), chips.half_of(20)), (1, 2))
        self.assertEqual(chips.half_window(7), (1, 19))
        self.assertEqual(chips.half_window(20), (20, 38))

    def test_wildcard_and_free_hit_cannot_be_played_in_gameweek_one(self):
        state = {'chips': fresh_chips()}
        for chip in ('wildcard', 'free_hit'):
            with self.assertRaisesRegex(ChipRuleError, 'Gameweek 1'):
                check_chip_playable(state, chip, 1)
        for chip in ('bench_boost', 'triple_captain'):
            check_chip_playable(state, chip, 1)

    def test_only_one_chip_per_gameweek(self):
        state = {'chips': fresh_chips()}
        state['chips']['bench_boost']['used_gameweeks'] = [8]
        with self.assertRaisesRegex(ChipRuleError, 'Only one chip'):
            check_chip_playable(state, 'triple_captain', 8)
        check_chip_playable(state, 'triple_captain', 9)

    def test_each_chip_can_be_used_once_per_half(self):
        state = {'chips': fresh_chips()}
        state['chips']['wildcard']['used_gameweeks'] = [6]
        with self.assertRaisesRegex(ChipRuleError, 'already used in Gameweek 6'):
            check_chip_playable(state, 'wildcard', 12)
        check_chip_playable(state, 'wildcard', 20)
        state['chips']['wildcard']['used_gameweeks'] = [6, 22]
        with self.assertRaisesRegex(ChipRuleError, 'already used in Gameweek 22'):
            check_chip_playable(state, 'wildcard', 30)

    def test_free_hit_cannot_be_played_in_both_gameweek_19_and_20(self):
        state = {'chips': fresh_chips()}
        state['chips']['free_hit']['used_gameweeks'] = [19]
        with self.assertRaisesRegex(ChipRuleError, 'both Gameweek 19 and Gameweek 20'):
            check_chip_playable(state, 'free_hit', 20)
        state['chips']['free_hit']['used_gameweeks'] = [20]
        with self.assertRaisesRegex(ChipRuleError, 'both Gameweek 19 and Gameweek 20'):
            check_chip_playable(state, 'free_hit', 19)
        state['chips']['free_hit']['used_gameweeks'] = [18]
        check_chip_playable(state, 'free_hit', 21)

    def test_availability_reports_window_and_gameweeks_left(self):
        state = {'chips': fresh_chips()}
        state['chips']['triple_captain']['used_gameweeks'] = [4]
        rows = {row['chip']: row for row in chip_availability(state, 15, {19: '2027-01-01T18:30:00Z'})}
        self.assertTrue(rows['wildcard']['available'])
        self.assertFalse(rows['triple_captain']['available'])
        self.assertEqual(rows['triple_captain']['used_gameweek'], 4)
        self.assertEqual(rows['wildcard']['gameweeks_left'], 5)  # GW15, 16, 17, 18, 19
        self.assertEqual(rows['wildcard']['window_last_gw'], 19)
        self.assertEqual(rows['wildcard']['window_deadline'], '2027-01-01T18:30:00Z')
        second_half = {row['chip']: row for row in chip_availability(state, 20)}
        self.assertTrue(second_half['triple_captain']['available'])  # the second set is fresh
        self.assertEqual(second_half['triple_captain']['gameweeks_left'], 19)

    def test_set_chip_enforces_the_half_season_rules(self):
        state = {'chips': fresh_chips(), 'game_week': 10, 'players': [], 'transfers': [], 'free_transfers': 1}
        state['chips']['wildcard'] = {'remaining': 1, 'used_gameweeks': [5]}
        with self.assertRaisesRegex(SquadValidationError, 'already used in Gameweek 5'):
            set_chip(_valid_state(state), 'wildcard')


def _valid_state(overrides):
    """A legal 15-player state so validate_state passes, with the test's chip data on top."""
    squad = make_squad()
    players = [{
        'id': int(row['id']), 'first_name': row['first_name'], 'second_name': row['second_name'],
        'position': row['element_type'], 'team': int(row['team']), 'purchase_price': 50,
        'current_price': 50, 'selling_price': 50, 'predicted_points': row['predicted_points'],
        'fixture_count': 1, 'status': 'a', 'news': '',
    } for row in squad.to_dict('records')]
    lineup = optimal_lineup(squad)
    state = {
        'players': players, 'bank': 0, 'free_transfers': 1, 'transfers': [], 'transfer_points_cost': 0,
        'active_chip': None, 'lineup': {k: lineup[k] for k in ('starters', 'bench', 'captain', 'vice_captain')},
    }
    state.update({k: v for k, v in overrides.items() if k != 'players'})
    return state


class LineupTests(unittest.TestCase):
    def test_optimal_lineup_is_legal_and_picks_the_best_formation(self):
        lineup = optimal_lineup(make_squad())
        squad = make_squad().set_index('id')
        positions = [squad.loc[i, 'element_type'] for i in lineup['starters']]
        self.assertEqual(len(lineup['starters']), 11)
        self.assertEqual(positions.count('GK'), 1)
        self.assertTrue(3 <= positions.count('DEF') <= 5)
        self.assertTrue(2 <= positions.count('MID') <= 5)
        self.assertTrue(1 <= positions.count('FWD') <= 3)
        self.assertEqual(lineup['captain'], 13)  # highest forecast
        self.assertEqual(lineup['vice_captain'], 8)
        self.assertEqual(len(lineup['bench']), 4)
        self.assertEqual(squad.loc[lineup['bench'][0], 'element_type'], 'GK')  # spare keeper first
        self.assertEqual(lineup['bench'][0], 2)

    def test_formation_follows_the_forecasts(self):
        attacking = make_squad({7: 0.1, 6: 0.2, 12: 6.0, 11: 6.0, 14: 7.0, 15: 7.0})
        lineup = optimal_lineup(attacking)
        defenders, midfielders, forwards = (int(n) for n in lineup['formation'].split('-'))
        self.assertEqual((defenders, midfielders, forwards), (3, 4, 3))  # fewest defenders, all three forwards

    def test_chips_change_expected_points(self):
        squad = make_squad()
        lineup = optimal_lineup(squad)
        points = chips.forecast_points(squad)
        base = expected_points(lineup, points)
        self.assertAlmostEqual(base, lineup['xi_points'] + points[13])  # captain counted twice
        self.assertAlmostEqual(expected_points(lineup, points, 'triple_captain') - base, points[13])
        self.assertAlmostEqual(expected_points(lineup, points, 'bench_boost') - base, lineup['bench_points'])
        self.assertAlmostEqual(bench_boost_forecast(squad)['forecast'], lineup['bench_points'])
        self.assertAlmostEqual(triple_captain_forecast(squad)['forecast'], points[13])


class FreeHitTests(unittest.TestCase):
    def pool(self):
        squad = make_squad()
        extras = pd.DataFrame([
            {'id': 100, 'first_name': 'Star', 'second_name': 'Forward', 'element_type': 'FWD', 'team': 100,
             'value': 50, 'predicted_points': 9.0},
            {'id': 101, 'first_name': 'Costly', 'second_name': 'Mid', 'element_type': 'MID', 'team': 101,
             'value': 130, 'predicted_points': 12.0},
        ])
        return pd.concat([squad, extras], ignore_index=True)

    def test_free_hit_finds_a_better_squad_when_the_budget_allows(self):
        squad = make_squad()
        result = free_hit_forecast(squad, self.pool(), budget=15 * 50)
        self.assertGreater(result['forecast_gap'], 0)
        self.assertIn('Star Forward', result['players_in'])
        self.assertNotIn('Costly Mid', result['players_in'])  # costs more than the budget allows
        self.assertEqual(len(result['squad']), 15)
        self.assertLessEqual(int(result['squad']['value'].sum()), 15 * 50)

    def test_a_bigger_budget_can_only_help(self):
        squad = make_squad()
        small = free_hit_forecast(squad, self.pool(), budget=15 * 50)['forecast_gap']
        large = free_hit_forecast(squad, self.pool(), budget=15 * 50 + 100)['forecast_gap']
        self.assertGreaterEqual(large, small)


class HistoryTests(unittest.TestCase):
    def record(self, gw, bb=(10, 8), tc=(6, 3), fh=(12, 6), wc=(6, 4, 2, 0)):
        return {'gw': gw, 'bb': {'forecast': bb[0], 'realized': bb[1]}, 'tc': {'forecast': tc[0], 'realized': tc[1]},
                'fh': {'forecast_gap': fh[0], 'realized_gain': fh[1]}, 'wc': {'gains': list(wc)}}

    def test_kappa_is_realised_over_forecast(self):
        summary = summarise_history([self.record(gw) for gw in range(3, 10)])
        self.assertAlmostEqual(summary['bench_boost']['kappa'], 0.8)
        self.assertAlmostEqual(summary['triple_captain']['kappa'], 0.5)
        self.assertAlmostEqual(summary['free_hit']['kappa'], 0.5)
        self.assertTrue(summary['bench_boost']['calibrated'])
        self.assertAlmostEqual(summary['wildcard']['kappa'], 12 / 12)  # 6+4+2+0 over a 12-point forecast

    def test_wildcard_ignores_gameweeks_without_a_full_horizon(self):
        records = [self.record(gw) for gw in range(3, 9)] + [self.record(9, wc=(5, 5)), self.record(10, wc=(5,))]
        wildcard = summarise_history(records)['wildcard']
        self.assertEqual(wildcard['n'], 6)
        self.assertEqual(wildcard['gameweeks'], [3, 4, 5, 6, 7, 8])

    def test_too_little_history_is_not_calibrated(self):
        summary = summarise_history([self.record(gw) for gw in (3, 4)])
        self.assertFalse(summary['bench_boost']['calibrated'])
        self.assertEqual(summary['bench_boost']['kappa'], 1.0)
        self.assertEqual(summary['free_hit']['kappa'], 0.5)  # selection bias makes 1.0 too generous

    def test_a_model_that_lost_money_gets_no_credit(self):
        records = [self.record(gw, fh=(10, -4)) for gw in range(3, 10)]
        self.assertEqual(summarise_history(records)['free_hit']['kappa'], 0.0)

    def test_kappa_is_capped(self):
        records = [self.record(gw, bb=(2, 40)) for gw in range(3, 10)]
        self.assertEqual(summarise_history(records)['bench_boost']['kappa'], 2.0)


class StoppingRuleTests(unittest.TestCase):
    def test_waiting_values_follow_the_best_of_k_draws(self):
        sample = [0.0, 10.0]
        values = waiting_values(sample, 3)
        self.assertEqual(values[0], 0.0)
        self.assertAlmostEqual(values[1], 5.0)    # one draw left
        self.assertAlmostEqual(values[2], 7.5)    # mean(max(0, 5), max(10, 5))
        self.assertAlmostEqual(values[3], 8.75)
        self.assertEqual(waiting_values(sample, 0), [0.0])

    def test_percentile_counts_ties_as_half(self):
        self.assertEqual(percentile_of(5, [1, 5, 9, 9]), 37.5)
        self.assertEqual(percentile_of(1, []), 0.0)

    def available(self, left=5, available=True, last=19):
        return {'available': available, 'reason': 'Already used in Gameweek 4 this half.', 'gameweeks_left': left,
                'window_last_gw': last}

    SAMPLE = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]

    def test_unavailable_chip(self):
        advice = recommend('wildcard', self.available(available=False), 9, self.SAMPLE)
        self.assertEqual(advice['verdict'], 'unavailable')
        self.assertIn('Already used', advice['reasons'][0])

    def test_not_enough_history(self):
        advice = recommend('bench_boost', self.available(), 9, [1.0, 2.0])
        self.assertEqual(advice['verdict'], 'no_data')

    def test_last_gameweek_of_the_window_means_use_it(self):
        advice = recommend('bench_boost', self.available(left=1), 1.0, self.SAMPLE)
        self.assertEqual(advice['verdict'], 'last_chance')

    def test_a_high_estimate_beats_waiting(self):
        advice = recommend('bench_boost', self.available(left=3), 11.0, self.SAMPLE)
        self.assertEqual(advice['verdict'], 'play_now')
        self.assertGreaterEqual(advice['estimate'], advice['wait_value'])

    def test_a_low_estimate_waits(self):
        advice = recommend('bench_boost', self.available(left=5), 3.0, self.SAMPLE)
        self.assertEqual(advice['verdict'], 'wait')
        self.assertGreater(advice['wait_value'], 3.0)
        self.assertGreater(advice['p_better_later'], 0.9)

    def test_more_time_left_makes_waiting_more_attractive(self):
        near = recommend('triple_captain', self.available(left=2), 8.0, self.SAMPLE)
        far = recommend('triple_captain', self.available(left=8), 8.0, self.SAMPLE)
        self.assertGreater(far['wait_value'], near['wait_value'])
        self.assertEqual(near['verdict'], 'play_now')
        self.assertEqual(far['verdict'], 'wait')

    def test_a_zero_estimate_is_never_worth_playing(self):
        advice = recommend('free_hit', self.available(left=2), 0.0, [-3.0, -1.0, 0.0, 0.0, 0.0])
        self.assertEqual(advice['verdict'], 'wait')

    def test_double_gameweek_ahead_holds_back_bench_boost_and_triple_captain(self):
        for chip in ('bench_boost', 'triple_captain'):
            advice = recommend(chip, self.available(left=4), 12.0, self.SAMPLE, {'future_doubles': [18], 'future_blanks': []})
            self.assertEqual(advice['verdict'], 'wait')
            self.assertIn('GW18', advice['reasons'][0])

    def test_blank_gameweek_ahead_holds_back_free_hit_only(self):
        schedule = {'future_doubles': [], 'future_blanks': [17]}
        self.assertEqual(recommend('free_hit', self.available(left=4), 12.0, self.SAMPLE, schedule)['verdict'], 'wait')
        self.assertEqual(recommend('bench_boost', self.available(left=4), 12.0, self.SAMPLE, schedule)['verdict'], 'play_now')

    def test_last_chance_ignores_the_schedule(self):
        advice = recommend('bench_boost', self.available(left=1), 3.0, self.SAMPLE, {'future_doubles': [20]})
        self.assertEqual(advice['verdict'], 'last_chance')


class ScheduleTests(unittest.TestCase):
    def fixtures(self):
        rows = []
        # GW5: all 6 teams play once. GW6: teams 1-4 play twice, 5 and 6 are blank.
        for event, pairs in {5: [(1, 2), (3, 4), (5, 6)], 6: [(1, 2), (3, 4), (1, 3), (2, 4)], 7: [(1, 2), (3, 4), (5, 6)]}.items():
            rows += [{'event': event, 'team_h': h, 'team_a': a} for h, a in pairs]
        rows.append({'event': None, 'team_h': 1, 'team_a': 2})
        return rows

    def test_double_and_blank_gameweeks_are_found(self):
        flags = schedule_flags(self.fixtures(), 5, 7, min_teams=2)
        self.assertEqual(flags[5]['double_teams'], [])
        self.assertEqual(flags[6]['double_teams'], [1, 2, 3, 4])
        self.assertEqual(flags[6]['blank_teams'], [5, 6])
        self.assertTrue(flags[6]['is_double'] and flags[6]['is_blank'])
        self.assertFalse(flags[5]['is_double'] or flags[5]['is_blank'])

    def test_small_doubles_do_not_count_by_default(self):
        flags = schedule_flags(self.fixtures(), 5, 7)  # needs 4 teams; GW6 has exactly 4 doubles, 2 blanks
        self.assertTrue(flags[6]['is_double'])
        self.assertFalse(flags[6]['is_blank'])

    def test_future_schedule_only_looks_ahead(self):
        flags = schedule_flags(self.fixtures(), 5, 7, min_teams=2)
        self.assertEqual(future_schedule(flags, 5), {'future_doubles': [6], 'future_blanks': [6]})
        self.assertEqual(future_schedule(flags, 6), {'future_doubles': [], 'future_blanks': []})


if __name__ == '__main__':
    unittest.main()
