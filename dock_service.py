"""Stand-alone docking API (AutoDock Vina).

Runs as its own Render service so Vina gets a full 512 MB instance instead of
sharing memory with the PyTorch models in app.py.
"""
import os
import time

from flask import Flask, jsonify, make_response, request
from flask_cors import CORS

import dock_ticket
import docking

# A ceiling for callers who reach this service directly, with no API in front
# of them to read a plan. Generous enough for the Lab tier's 100, small enough
# that one screen cannot occupy the box for a day.
MAX_SCREEN_LIGANDS = int(os.environ.get('MAX_SCREEN_LIGANDS', '100'))
import redock

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
# X-SmileBERTa-Client must be allowed or the browser's preflight blocks the
# header and every caller silently falls back to the shared IP bucket.
CORS(app, origins='*', allow_headers=['Content-Type', 'Authorization', 'X-SmileBERTa-Client'],
     methods=['GET', 'POST', 'OPTIONS'])
STARTED_AT = time.time()
# Validate the docking page's example structures once, in the background, so the
# first visitor to click "Validate this setup" gets a real result immediately.
redock.start_warm_thread()


@app.route('/<path:_routes>', methods=['OPTIONS'])
def options_handler(_routes):
    return make_response('', 204)


@app.route('/', methods=['GET'])
@app.route('/health', methods=['GET'])
def health():
    # 'forwarded' reports whether the proxy is passing X-Forwarded-For. If it
    # were ever false in production, every caller would collapse onto the Docker
    # gateway address and share a single rate-limit bucket, locking everyone out
    # at the hourly cap. No address is disclosed, only whether the header exists.
    return jsonify({'status': 'ok', 'service': 'docking', 'docking': docking.DOCKING_AVAILABLE, 'vina': docking.VINA_VERSION,
                    'smina': docking.SMINA_VERSION, 'consensus': docking.CONSENSUS_AVAILABLE,
                    'uptime': round(time.time() - STARTED_AT), 'rss_mb': docking.rss_mb(),
                    'forwarded': bool(request.headers.get('X-Forwarded-For')),
                    'redock_cache': redock.cache_stats(),
                    'queue': docking.queue_stats()})


@app.route('/dock/engines', methods=['GET'])
def dock_engines():
    """Which engines this host has, so a page can stop offering what it lacks."""
    return jsonify(docking.engines())


@app.route('/dock', methods=['POST'])
def dock_submit():
    try:
        body = request.get_json(silent=True) or {}
        # No database here, so nobody can be authenticated: every caller is
        # rate-limited by client IP. `consensus` costs a second search over the
        # same prepared inputs, so it is charged as one and a half jobs against
        # the hourly allowance rather than one.
        consensus = bool(body.get('consensus'))
        # The queue band comes from a signed ticket the API issued, because
        # this service has no database and cannot know who is calling. An
        # absent, forged or stale ticket is the free band, never better, so a
        # misconfiguration costs a paying user their queue position instead of
        # handing everybody priority. See dock_ticket.py.
        band = dock_ticket.band_of(request.headers.get('X-Dock-Ticket')
                                   or body.get('ticket'))
        # The ligand cap is the API's to enforce, because only it knows the
        # plan. This service applies a hard ceiling of its own so a direct
        # caller cannot queue a thousand-ligand screen on a two-core box.
        n_lig = len(body.get('ligands') or []) or 1
        return jsonify({'job_id': docking.submit(body,
                                                 ip=docking.client_ip(request),
                                                 cid=docking.client_id(request),
                                                 consensus=consensus,
                                                 priority=band,
                                                 max_ligands=MAX_SCREEN_LIGANDS,
                                                 rate_weight=(1.5 if consensus else 1.0) * n_lig)})
    except docking.DockingError as e:
        return jsonify({'error': str(e)}), 400


@app.route('/dock/validate', methods=['POST'])
def dock_validate():
    """Redock a structure's own co-crystallised ligand and measure the error."""
    data = request.get_json(silent=True) or {}
    try:
        job_id, cached = redock.start(data.get('pdb_id'), data.get('exhaustiveness', 4),
                                      data.get('num_poses', 9),
                                      ip=docking.client_ip(request),
                                      cid=docking.client_id(request))
        return jsonify({'job_id': job_id, 'cached': cached})
    except redock.RedockError as e:
        return jsonify({'error': str(e)}), 400
    except docking.DockingError as e:
        return jsonify({'error': str(e)}), 400


@app.route('/dock/validate/<job_id>', methods=['GET'])
def dock_validate_status(job_id):
    st = redock.status(job_id)
    if not st:
        return jsonify({'error': 'Validation run not found (it may have expired or the '
                                 'server restarted)'}), 404
    return jsonify(st)


@app.route('/dock/<job_id>', methods=['GET'])
def dock_status(job_id):
    job = docking.get_job(job_id)
    if not job:
        return jsonify({'error': 'Job not found (it may have expired or the server restarted)'}), 404
    return jsonify(job)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5002)), threaded=True)
