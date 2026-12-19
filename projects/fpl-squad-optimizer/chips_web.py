"""Chip advisor endpoints: rules, per-chip estimates and the walk-forward backtest job."""
from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime, timezone
import json
import logging
import threading
import time
from _thread import LockType
from pathlib import Path
from typing import Any, Callable

import requests
from flask import Blueprint, jsonify, render_template, request

from chip_advice import build_chip_advice, static_rules
from chip_backtest import is_current, latest_entry_id, load_backtest, run_chip_backtest, save_backtest
from feature_cache import load_or_build_feature_cache
from utils import FPL_API_BASE, build_features, get_runtime_context

_API_TTL_SECONDS = 600


def create_chip_blueprint(
    database: Path,
    compute_guard: LockType,
    artifact_lock: AbstractContextManager,
    live_context: Callable[[str], dict[str, Any]],
) -> Blueprint:
    """``live_context(model)`` returns the scored squad, eligible pool, budget and state."""
    blueprint = Blueprint('chip_advisor', __name__)
    logger = logging.getLogger(__name__)
    job_lock = threading.Lock()
    job: dict[str, Any] = {
        'status': 'idle', 'progress': 0, 'message': 'No backtest is running.',
        'started_at': None, 'finished_at': None, 'error': None,
    }
    api_cache: dict[str, Any] = {'at': 0.0, 'deadlines': {}, 'fixtures': [], 'next_event': None, 'ok': False}

    def snapshot() -> dict[str, Any]:
        with job_lock:
            return dict(job)

    def update(**changes: Any) -> None:
        with job_lock:
            job.update(changes)

    def official_schedule() -> dict[str, Any]:
        """Deadlines and fixtures from the FPL API, cached; empty when offline."""
        if time.time() - api_cache['at'] < _API_TTL_SECONDS and api_cache['ok']:
            return api_cache
        try:
            bootstrap = requests.get(f'{FPL_API_BASE}/bootstrap-static/', timeout=10)
            bootstrap.raise_for_status()
            fixtures = requests.get(f'{FPL_API_BASE}/fixtures/', timeout=10)
            fixtures.raise_for_status()
            events = bootstrap.json().get('events', [])
            api_cache.update(
                at=time.time(), ok=True, fixtures=fixtures.json(),
                deadlines={int(e['id']): e['deadline_time'] for e in events},
                next_event=next((int(e['id']) for e in events if e.get('is_next')), None),
            )
        except (requests.RequestException, ValueError, KeyError) as error:
            logger.info('Chip advisor could not reach the FPL API: %s', error)
            api_cache.update(at=time.time(), ok=False, fixtures=[], deadlines={}, next_event=None)
        return api_cache

    def rejection():
        if request.remote_addr not in ('127.0.0.1', '::1', None):
            return jsonify(ok=False, error='Chip advisor actions are localhost-only.'), 403
        origin = request.headers.get('Origin')
        if origin and origin.rstrip('/') != request.host_url.rstrip('/'):
            return jsonify(ok=False, error='Cross-origin chip advisor actions are rejected.'), 403
        if not request.is_json:
            return jsonify(ok=False, error='Chip advisor actions require JSON.'), 415
        return None

    def backtest_worker() -> None:
        try:
            runtime = get_runtime_context(str(database))
            with artifact_lock:
                all_data, _ = load_or_build_feature_cache(str(database), build_features)

            def progress(done: int, total: int, message: str) -> None:
                update(progress=int(100 * done / max(total, 1)), message=message)

            history = run_chip_backtest(database, all_data, runtime, progress=progress)
            save_backtest(history)
            update(status='succeeded', progress=100, message='Backtest finished.',
                   finished_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        except Exception as error:  # surfaced to the page, never swallowed silently
            logger.exception('Chip backtest failed')
            update(status='failed', error=str(error), message=f'Backtest failed: {error}',
                   finished_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        finally:
            compute_guard.release()

    @blueprint.get('/chip-advisor')
    def page():
        return render_template('chip_advisor.html', data=json.dumps({'rules': static_rules()}))

    @blueprint.get('/api/chips/rules')
    def rules():
        return jsonify(static_rules())

    @blueprint.get('/api/chips/advice')
    def advice():
        model = request.args.get('model', 'xgboost').lower()
        try:
            context = live_context(model)
        except Exception as error:
            logger.exception('Chip advisor could not build the live context')
            return jsonify(ok=False, error=str(error), rules=static_rules()), 503
        runtime = context['runtime']
        entry_id = latest_entry_id(database)
        history = load_backtest(runtime['season'], entry_id) if entry_id is not None else None
        schedule = official_schedule()
        result = build_chip_advice(
            squad=context['squad'], pool=context['pool'], budget=context['budget'],
            state=context['state'], game_week=int(runtime['target_game_week']),
            history=history, deadlines=schedule['deadlines'], fixtures=schedule['fixtures'],
        )
        current = is_current(history, int(runtime['latest_completed_game_week']))
        behind = (
            schedule['next_event'] is not None
            and int(schedule['next_event']) > int(runtime['target_game_week'])
        )
        return jsonify({
            'ok': True,
            **result,
            'model': context.get('model_type', model),
            'entry_id': entry_id,
            'data_behind': {'local_gw': int(runtime['target_game_week']), 'official_gw': schedule['next_event']} if behind else None,
            'backtest': {
                **snapshot(),
                'exists': history is not None,
                'current': current,
                'needs_run': entry_id is not None and not current,
                'has_entry': entry_id is not None,
            },
        })

    @blueprint.post('/api/chips/backtest')
    def start_backtest():
        blocked = rejection()
        if blocked is not None:
            return blocked
        if latest_entry_id(database) is None:
            return jsonify(ok=False, error='Import your FPL team on the main page first.'), 409
        if not compute_guard.acquire(blocking=False):
            return jsonify(ok=False, error='Training or another evaluation is running. Try again when it finishes.'), 409
        update(status='running', progress=0, message='Starting the walk-forward backtest.',
               started_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               finished_at=None, error=None)
        threading.Thread(target=backtest_worker, daemon=True, name='chip-backtest').start()
        return jsonify(ok=True, **snapshot()), 202

    @blueprint.get('/api/chips/backtest/status')
    def backtest_status():
        return jsonify(ok=True, **snapshot())

    return blueprint
