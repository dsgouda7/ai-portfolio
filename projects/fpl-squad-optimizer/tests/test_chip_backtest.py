import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

import chip_backtest as cb
from chips import optimal_lineup
from tests.test_chips import make_squad


def user_squad(budget=750):
    frame = make_squad()
    players = [
        {k: row[k] for k in ('id', 'first_name', 'second_name', 'element_type', 'team', 'value')}
        for row in frame.to_dict('records')
    ]
    lineup = optimal_lineup(frame)
    return {
        'players': players, 'budget': budget, 'official_points': 0,
        'official_lineup': {k: lineup[k] for k in ('starters', 'bench', 'captain', 'vice_captain')},
    }


def pool_for(extra_forward_forecast=9.0):
    frame = make_squad()
    extra = pd.DataFrame([{
        'id': 100, 'first_name': 'Star', 'second_name': 'Forward', 'element_type': 'FWD', 'team': 100,
        'value': 50, 'predicted_points': extra_forward_forecast,
    }])
    return pd.concat([frame, extra], ignore_index=True)


def best_squad_solver(pool, max_per_team, max_spend):
    """Stand-in for the MILP: the user's squad with the weakest forward swapped for the star."""
    squad = pool[pool['id'] != 15]
    squad = squad[squad['id'] != 100].copy()
    star = pool[pool['id'] == 100]
    return pd.concat([squad, star], ignore_index=True), {}


def actuals_for(points):
    return {int(i): {'points': int(p), 'minutes': 90 if p is not None else 0, 'played': True} for i, p in points.items()}


class EvaluateGameweekTests(unittest.TestCase):
    def setUp(self):
        self.squad = user_squad()
        self.lineup = optimal_lineup(make_squad())
        # Everyone scores 2, except a few players we can reason about.
        self.points = {i: 2 for i in range(1, 16)}
        self.points[13] = 11      # the forecast captain
        self.points[100] = 15     # the Free Hit star
        self.points[2] = 3        # spare keeper
        self.actuals = {5: actuals_for(self.points), 6: actuals_for(self.points), 7: actuals_for(self.points)}
        self.forecasts = {gw: pool_for() for gw in (5, 6, 7)}
        self.squads = {gw: user_squad() for gw in (5, 6, 7)}

    def evaluate(self, gw=5, horizon=3):
        return cb.evaluate_gameweek(gw, self.forecasts, self.actuals, self.squads, horizon, best_squad_solver)

    def test_bench_boost_realises_the_benched_players_actual_points(self):
        record = self.evaluate()
        bench_points = sum(self.points[i] for i in self.lineup['bench'])
        self.assertEqual(record['bb']['realized'], bench_points)
        self.assertAlmostEqual(record['bb']['forecast'], self.lineup['bench_points'], places=2)

    def test_triple_captain_realises_one_more_copy_of_the_captain(self):
        record = self.evaluate()
        self.assertEqual(self.lineup['captain'], 13)
        self.assertEqual(record['tc']['realized'], self.points[13])
        self.assertAlmostEqual(record['tc']['forecast'], 8.0, places=2)

    def test_free_hit_gain_is_the_new_squad_minus_the_old_one(self):
        record = self.evaluate()
        # The star replaces forward 15, who is outside the XI, so the XI changes by his place.
        self.assertGreater(record['fh']['forecast_gap'], 0)
        old = self._score(self.squad['players'], self.lineup)
        new_players = [p for p in self.squad['players'] if p['id'] != 15] + [
            {'id': 100, 'first_name': 'Star', 'second_name': 'Forward', 'element_type': 'FWD', 'team': 100, 'value': 50}
        ]
        new_lineup = optimal_lineup(pool_for().query('id != 15'))
        self.assertEqual(record['fh']['realized_gain'], self._score(new_players, new_lineup) - old)
        self.assertGreater(record['fh']['realized_gain'], 0)

    def _score(self, players, lineup):
        return cb._score(players, lineup, self.actuals[5])

    def test_wildcard_follows_the_kept_squad_for_the_horizon_only(self):
        self.assertEqual(len(self.evaluate(5, horizon=3)['wc']['gains']), 3)
        self.assertEqual(len(self.evaluate(6, horizon=3)['wc']['gains']), 2)   # GW6 and GW7 only
        self.assertEqual(len(self.evaluate(7, horizon=3)['wc']['gains']), 1)
        first = self.evaluate(5)['wc']['gains']
        self.assertEqual(first[0], self.evaluate(5)['fh']['realized_gain'])  # lag 0 is the Free Hit gain

    def test_compute_records_uses_only_gameweeks_present_everywhere(self):
        del self.actuals[7]
        records = cb.compute_records(self.forecasts, self.actuals, self.squads, 3, best_squad_solver)
        self.assertEqual([r['gw'] for r in records], [5, 6])

    def test_progress_is_reported(self):
        seen = []
        cb.compute_records(self.forecasts, self.actuals, self.squads, 3, best_squad_solver,
                           progress=lambda done, total, message: seen.append((done, total)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])


class ReplayAndStorageTests(unittest.TestCase):
    def test_replay_check_matches_official_points_and_flags_differences(self):
        squad = user_squad()
        actuals = actuals_for({i: 2 for i in range(1, 16)})
        official = cb._score(squad['players'], squad['official_lineup'], actuals)
        squads = {5: {**squad, 'official_points': official}, 6: {**squad, 'official_points': official + 3}}
        result = cb.replay_check(squads, {5: actuals, 6: actuals})
        self.assertEqual(result['gameweeks'], 2)
        self.assertEqual(result['exact'], 1)
        self.assertEqual(result['max_abs_diff'], 3)
        self.assertEqual(result['differences'], {'6': -3})

    def test_history_round_trips_and_goes_stale_once_new_gameweeks_finish(self):
        history = {'version': cb.BACKTEST_VERSION, 'season': '2026-27', 'entry_id': 7, 'through_gw': 14, 'records': []}
        with tempfile.TemporaryDirectory() as folder:
            path = cb.save_backtest(history, Path(folder))
            self.assertTrue(path.exists())
            self.assertEqual(cb.load_backtest('2026-27', 7, Path(folder))['through_gw'], 14)
            self.assertIsNone(cb.load_backtest('2026-27', 8, Path(folder)))
            path.write_text('{not json', encoding='utf-8')
            self.assertIsNone(cb.load_backtest('2026-27', 7, Path(folder)))
            path.write_text('{"version": 0}', encoding='utf-8')
            self.assertIsNone(cb.load_backtest('2026-27', 7, Path(folder)))
        self.assertTrue(cb.is_current(history, 14))
        self.assertFalse(cb.is_current(history, 15))
        self.assertFalse(cb.is_current(None, 1))


class EntryLoadingTests(unittest.TestCase):
    def build_database(self, folder):
        path = Path(folder) / 'test.db'
        with closing(sqlite3.connect(path)) as db:
            db.executescript(
                """
                CREATE TABLE fpl_entry_sync (entry_id INTEGER PRIMARY KEY, started_event INTEGER, current_event INTEGER, synced_at TEXT);
                CREATE TABLE fpl_entry_gameweeks (entry_id INTEGER, event INTEGER, points INTEGER, total_points INTEGER,
                    event_rank INTEGER, overall_rank INTEGER, bank INTEGER, squad_value INTEGER, event_transfers INTEGER,
                    event_transfers_cost INTEGER, points_on_bench INTEGER, active_chip TEXT, synced_at TEXT);
                CREATE TABLE fpl_entry_picks (entry_id INTEGER, event INTEGER, player_id INTEGER, pick_position INTEGER,
                    multiplier INTEGER, is_captain INTEGER, is_vice_captain INTEGER, element_type INTEGER);
                CREATE TABLE players_raw (id INTEGER, first_name TEXT, second_name TEXT, element_type INTEGER, team INTEGER);
                """
            )
            db.execute("INSERT INTO fpl_entry_sync VALUES (11, 3, 5, '2026-01-01')")
            db.execute("INSERT INTO fpl_entry_sync VALUES (12, 3, 5, '2026-02-01')")
            db.execute("INSERT INTO fpl_entry_gameweeks VALUES (12, 5, 55, 55, 1, 1, 20, 1000, 0, 0, 6, NULL, 'x')")
            types = [1, 1] + [2] * 5 + [3] * 5 + [4] * 3
            for index, element_type in enumerate(types, start=1):
                db.execute("INSERT INTO players_raw VALUES (?, 'P', ?, ?, ?)", (index, str(index), element_type, index))
                db.execute("INSERT INTO fpl_entry_picks VALUES (12, 5, ?, ?, 1, ?, ?, ?)",
                           (index, index, 1 if index == 13 else 0, 1 if index == 8 else 0, element_type))
            db.commit()
        return path

    def test_loads_the_latest_synced_entry_and_builds_squads(self):
        with tempfile.TemporaryDirectory() as folder:
            database = self.build_database(folder)
            self.assertEqual(cb.latest_entry_id(database), 12)
            entry = cb.load_entry(database)
            self.assertEqual(entry['entry_id'], 12)
            squads = cb.user_squads(entry, {5: {i: 50 for i in range(1, 16)}})
            squad = squads[5]
            self.assertEqual(squad['budget'], 1020)  # squad value plus bank
            self.assertEqual(len(squad['players']), 15)
            self.assertEqual(squad['official_lineup']['captain'], 13)
            self.assertEqual(squad['official_lineup']['vice_captain'], 8)
            self.assertEqual(squad['official_lineup']['bench'], [12, 13, 14, 15])
            self.assertEqual(squad['players'][0]['element_type'], 'GK')

    def test_no_entry_means_no_backtest(self):
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / 'empty.db'
            sqlite3.connect(empty).close()
            self.assertIsNone(cb.latest_entry_id(empty))
            self.assertIsNone(cb.load_entry(empty))


if __name__ == '__main__':
    unittest.main()
