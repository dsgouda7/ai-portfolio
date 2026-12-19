import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests
from flask import Flask

sys.path.insert(0, str(Path(__file__).parent.parent))

import chip_backtest as cb
from chips import CHIPS
from chips_web import create_chip_blueprint
from tests.test_chips import _valid_state, fresh_chips, make_squad

TEMPLATES = Path(__file__).parent.parent / 'fpl-generator' / 'templates'


def live_context(model):
    squad = make_squad()
    extra = pd.DataFrame([{
        'id': 100, 'first_name': 'Star', 'second_name': 'Forward', 'element_type': 'FWD', 'team': 100,
        'value': 50, 'predicted_points': 9.0,
    }])
    state = _valid_state({'game_week': 15, 'chips': fresh_chips()})
    return {
        'squad': squad, 'pool': pd.concat([squad, extra], ignore_index=True), 'budget': 750, 'state': state,
        'runtime': {'season': '2026-27', 'target_game_week': 15, 'latest_completed_game_week': 14},
        'model_type': model,
    }


class ChipEndpointTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.database = Path(self.folder.name) / 'test.db'
        sqlite3.connect(self.database).close()
        self.guard = threading.Lock()
        app = Flask(__name__, template_folder=str(TEMPLATES))
        app.register_blueprint(create_chip_blueprint(self.database, self.guard, nullcontext(), live_context))
        self.client = app.test_client()
        offline = patch('chips_web.requests.get', side_effect=requests.ConnectionError('offline'))
        offline.start()
        self.addCleanup(offline.stop)

    def test_page_and_rules_are_served(self):
        page = self.client.get('/chip-advisor')
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn('Chip advisor', html)
        self.assertIn('Triple Captain', html)
        rules = self.client.get('/api/chips/rules').get_json()
        self.assertEqual([chip['chip'] for chip in rules['chips']], list(CHIPS))
        self.assertTrue(any('Gameweek 19' in rule for rule in rules['general']))

    def test_advice_covers_every_chip_even_without_an_entry_or_network(self):
        body = self.client.get('/api/chips/advice').get_json()
        self.assertTrue(body['ok'])
        self.assertEqual([chip['chip'] for chip in body['chips']], list(CHIPS))
        self.assertEqual(body['game_week'], 15)
        self.assertEqual(body['window']['last_gw'], 19)
        self.assertEqual(body['window']['gameweeks_left'], 5)
        self.assertFalse(body['backtest']['has_entry'])
        self.assertFalse(body['schedule']['known'])
        for chip in body['chips']:
            self.assertEqual(chip['verdict'], 'no_data')  # no history, so no play-now-or-wait advice
            self.assertFalse(chip['calibrated'])
        by_chip = {chip['chip']: chip for chip in body['chips']}
        self.assertEqual(by_chip['triple_captain']['detail']['captain'], 'FWD 13')
        self.assertGreater(by_chip['free_hit']['forecast'], 0)
        self.assertIn('Star Forward', by_chip['free_hit']['detail']['players_in'])

    def test_used_chip_is_reported_unavailable(self):
        def used(model):
            context = live_context(model)
            context['state']['chips']['bench_boost'] = {'remaining': 1, 'used_gameweeks': [6]}
            return context

        app = Flask(__name__, template_folder=str(TEMPLATES))
        app.register_blueprint(create_chip_blueprint(self.database, self.guard, nullcontext(), used))
        body = app.test_client().get('/api/chips/advice').get_json()
        bench_boost = next(chip for chip in body['chips'] if chip['chip'] == 'bench_boost')
        self.assertEqual(bench_boost['verdict'], 'unavailable')
        self.assertEqual(bench_boost['availability']['used_gameweek'], 6)

    def test_missing_squad_gives_a_readable_error_with_the_rules(self):
        def broken(model):
            raise RuntimeError('No squad is saved yet.')

        app = Flask(__name__, template_folder=str(TEMPLATES))
        app.register_blueprint(create_chip_blueprint(self.database, self.guard, nullcontext(), broken))
        with self.assertLogs('chips_web', level='ERROR'):
            response = app.test_client().get('/api/chips/advice')
        self.assertEqual(response.status_code, 503)
        body = response.get_json()
        self.assertFalse(body['ok'])
        self.assertIn('No squad is saved yet', body['error'])
        self.assertEqual(len(body['rules']['chips']), 4)

    def test_backtest_needs_json_and_a_synced_entry(self):
        self.assertEqual(self.client.post('/api/chips/backtest', data='{}').status_code, 415)
        response = self.client.post('/api/chips/backtest', json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn('Import your FPL team', response.get_json()['error'])

    def test_backtest_is_refused_while_training_holds_the_compute_guard(self):
        with closing(sqlite3.connect(self.database)) as db:
            db.execute('CREATE TABLE fpl_entry_sync (entry_id INTEGER, started_event INTEGER, current_event INTEGER, synced_at TEXT)')
            db.execute("INSERT INTO fpl_entry_sync VALUES (1, 3, 5, 'x')")
            db.commit()
        self.guard.acquire()
        self.addCleanup(self.guard.release)
        response = self.client.post('/api/chips/backtest', json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn('Training', response.get_json()['error'])

    def test_cross_origin_requests_are_rejected(self):
        response = self.client.post('/api/chips/backtest', json={}, headers={'Origin': 'http://evil.example'})
        self.assertEqual(response.status_code, 403)

    def test_status_endpoint_reports_idle(self):
        body = self.client.get('/api/chips/backtest/status').get_json()
        self.assertEqual(body['status'], 'idle')


class AdviceWithHistoryTests(unittest.TestCase):
    def test_saved_history_calibrates_and_drives_the_verdict(self):
        records = [
            {'gw': gw, 'bb': {'forecast': 10, 'realized': 6 + gw % 3}, 'tc': {'forecast': 6, 'realized': 3},
             'fh': {'forecast_gap': 12, 'realized_gain': 4 + gw}, 'wc': {'gains': [4, 3, 2, 1]}}
            for gw in range(3, 12)
        ]
        history = {'version': cb.BACKTEST_VERSION, 'season': '2026-27', 'entry_id': 1, 'through_gw': 11, 'wc_horizon': 4,
                   'records': records, 'replay': {'gameweeks': 9, 'exact': 9, 'max_abs_diff': 0}, 'notes': ['n']}
        from chip_advice import build_chip_advice
        context = live_context('xgboost')
        advice = build_chip_advice(context['squad'], context['pool'], context['budget'], context['state'], 15, history)
        by_chip = {chip['chip']: chip for chip in advice['chips']}
        self.assertTrue(all(chip['calibrated'] for chip in advice['chips']))
        self.assertAlmostEqual(by_chip['triple_captain']['kappa'], 0.5)
        self.assertAlmostEqual(by_chip['triple_captain']['estimate'], by_chip['triple_captain']['forecast'] * 0.5, places=1)
        self.assertEqual(by_chip['bench_boost']['history']['n'], 9)
        self.assertIn(by_chip['bench_boost']['verdict'], ('play_now', 'wait'))
        self.assertEqual(advice['history']['gameweeks'], 9)

    def test_waiting_is_judged_on_past_estimates_not_lucky_results(self):
        # One huge real result among flat forecasts must not make waiting look valuable.
        records = [
            {'gw': gw, 'bb': {'forecast': 10, 'realized': 90 if gw == 3 else 0}, 'tc': {'forecast': 6, 'realized': 3},
             'fh': {'forecast_gap': 12, 'realized_gain': 5}, 'wc': {'gains': [4, 3, 2, 1]}}
            for gw in range(3, 12)
        ]
        history = {'version': cb.BACKTEST_VERSION, 'season': '2026-27', 'entry_id': 1, 'through_gw': 11, 'wc_horizon': 4,
                   'records': records, 'replay': {}, 'notes': []}
        from chip_advice import build_chip_advice
        context = live_context('xgboost')
        advice = build_chip_advice(context['squad'], context['pool'], context['budget'], context['state'], 15, history)
        bench_boost = next(chip for chip in advice['chips'] if chip['chip'] == 'bench_boost')
        self.assertAlmostEqual(bench_boost['kappa'], 1.0)
        self.assertAlmostEqual(bench_boost['wait_value'], 10.0, places=2)  # the flat forecast, not the 90-point outlier
        self.assertEqual(bench_boost['history']['realized'][0], 90)         # the real result is still shown as evidence


if __name__ == '__main__':
    unittest.main()
