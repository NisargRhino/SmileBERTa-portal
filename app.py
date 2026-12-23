"""SmileBERTa API — accounts, saved workspace, ML models, molecule builder and docking."""
import calendar
import json
import os
import secrets
import threading
from collections import OrderedDict
import time
from functools import wraps

from flask import Flask, Response, g, jsonify, make_response, request, send_file
from flask_cors import CORS
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from werkzeug.security import check_password_hash, generate_password_hash

import admet
import apikeys
import bert
import db
import billing
import entitlements
import tools_extra
import tools_chem
import tools_bio
import tools_data
import tools_design
import tools_pocket
import library
import academy
import metrics
import orgs
import outreach
from config import pricing
from config import site as SITE
import dock_ticket
import docking
import models
import notebooks
import redock
from chem_tools import (ChemError, analyze, builder_export, conformer_search, depict_svg, embed_3d,
                        mol_from_atoms, mol_from_smiles, mol_to_builder_json, optimize_geometry)
from combine_frag import combine_fragments
from fragpred import calculate_properties, cleanup_molecule_rdkit, load_fragment_model, predict_fragment_detailed
from predict_drug_classification import classify_detailed, drug_class_options, load_classification_model

# torch is deliberately NOT imported here. It costs ~155 MB resident, and this
# process may serve many requests -- /analyze, /depict, ADMET, docking -- that
# never run a model. The thread limit it used to set is now set in
# models.get_model, on the first load that actually needs torch.

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
CORS(app, origins='*', supports_credentials=False,
     allow_headers=['Content-Type', 'Authorization', 'X-SmileBERTa-Client', 'X-Anthropic-Key'],
     methods=['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'])

TOKEN_TTL_DAYS = 90
MAX_ITEM_BYTES = 6 * 1024 * 1024
ITEM_KINDS = {'molecule', 'fragment', 'classification', 'docking', 'structure', 'combination', 'note',
               'admet'}
STARTED_AT = time.time()
# ADMET is pure RDKit (a few ms per molecule), so the batch cap is generous.
ADMET_BATCH_MAX = int(os.environ.get('ADMET_BATCH_MAX', '200'))
# Accounts with admin ("master") rights, e.g. ADMIN_USERNAMES=nisarg.shah@emory.edu
ADMIN_USERNAMES = {u.strip().lower() for u in os.environ.get('ADMIN_USERNAMES', '').split(',') if u.strip()}


def is_admin_name(username):
    return bool(username) and username.lower() in ADMIN_USERNAMES

db.init_db()

# ── Model warm-up ────────────────────────────────────────────────────────────
# Load both transformer models in the background so the port binds immediately
# (Render health checks) while requests that need a model wait for it.

_models_state = {'classification': 'loading'}


def _warm_models():
    # Only the classifier is pre-loaded; the fragment model loads on first use (see models.py).
    try:
        load_classification_model()
        _models_state['classification'] = 'ready'
    except Exception as e:  # pragma: no cover
        _models_state['classification'] = 'error: ' + str(e)[:120]


if os.environ.get('SKIP_MODEL_WARMUP') != '1':
    threading.Thread(target=_warm_models, daemon=True).start()
else:
    # Say so, rather than leaving the initial 'loading' in place forever.
    # /health reporting a permanent "loading" is worse than reporting nothing:
    # it looks like a hung startup when it is a deliberate setting.
    _models_state['classification'] = 'lazy (SKIP_MODEL_WARMUP=1; loads on '
    _models_state['classification'] += 'first request)'


# ── Helpers ──────────────────────────────────────────────────────────────────

def err(msg, code=400):
    return jsonify({'error': msg}), code


def body():
    return request.get_json(silent=True) or {}


@app.before_request
def _reject_bad_api_keys():
    """Turn an unusable API key into a 401 before any handler runs.

    A key that looks like one and does not resolve is revoked, mistyped, or
    from another deployment. Treating it as an anonymous caller would answer
    200 against the free tier's limits, so a script would keep working at the
    wrong allowance with no way to discover why. This is checked here rather
    than inside current_user(), which is called from handlers that cannot
    return a response of their own.
    """
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return None
    token = auth[7:].strip()
    if not apikeys.looks_like_key(token):
        return None
    with db.connect() as conn:
        row = apikeys.resolve(conn, token)
    if row is None:
        return jsonify({'error': 'That API key is not valid. It may have been '
                                 'revoked. Create a new one at /api.'}), 401
    # Cached for current_user(), which several handlers call: resolving twice
    # would double the database work on every API request.
    g.api_key_user = row
    g.api_key_id = row.get('api_key_id')
    return None


def current_user():
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return None
    token = auth[7:].strip()
    if not token:
        return None

    # An API key authenticates as its owner on the routes that already exist,
    # rather than a parallel /v1/ surface beside them: thirty tools do not need
    # sixty routes, and two copies of a handler drift the moment one is fixed.
    # The prefix decides which table to look in, and getting that wrong costs
    # one wasted query rather than anything else, because both paths still
    # verify against their own table. The call is flagged on `g` so the
    # metering decorator can charge the API allowance as well as the tool's.
    if apikeys.looks_like_key(token):
        # Resolved once by the before_request hook above, which has already
        # rejected anything that does not resolve, so reaching here with no
        # cached user means the hook did not run (a test calling this
        # directly) and the lookup is repeated.
        cached = getattr(g, 'api_key_user', None)
        if cached is not None:
            return cached
        with db.connect() as conn:
            row = apikeys.resolve(conn, token)
        if row:
            g.api_key_id = row.get('api_key_id')
        return row

    with db.connect() as conn:
        row = conn.one('SELECT u.id, u.username, u.created_at, u.train_consent, '
                       't.created_at AS token_created '
                       'FROM users u JOIN tokens t ON u.id = t.user_id WHERE t.token = ?', (token,))
    if not row:
        return None
    created = row.get('token_created')
    if created is not None:
        # DB timestamps are UTC without tz info; interpret them as UTC on any host.
        ts = calendar.timegm(created.timetuple()) if hasattr(created, 'timetuple') else _parse_ts(created)
        if ts and time.time() - ts > TOKEN_TTL_DAYS * 86400:
            return None
    return row


def _parse_ts(s):
    try:
        return calendar.timegm(time.strptime(str(s)[:19], '%Y-%m-%d %H:%M:%S'))
    except Exception:
        return None


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            return err('Not authenticated', 401)
        return fn(user, *args, **kwargs)
    return wrapper


# ── Metering (Phase 4.4) ─────────────────────────────────────────────────────
# Every metered route carries this. It checks the allowance before the work
# runs and records the event after it succeeds, so a failed call does not
# consume somebody's quota.
#
# It fails closed: if the ledger cannot be read, the call is denied. An open
# meter is an unbounded bill. The single exception is in entitlements.py, for
# resources whose marginal cost is zero, where a database blip would
# otherwise take the site down for no saving.

def meter_ident(user):
    """Who this call is billed to: the account, else the browser."""
    if user:
        return 'user:%s' % user['id']
    return 'client:%s' % docking.client_id(request)


def limit_payload(exc):
    """The body of a 429. Names the limit, when it resets, and the way out."""
    st = exc.state
    tier = pricing.TIERS.get(st.get('plan') or 'free', {})
    nxt = {'free': 'researcher', 'researcher': 'lab'}.get(st.get('plan'))
    upgrade = pricing.TIERS.get(nxt) if nxt else None
    pack = {'bert_messages': 'bert_100', 'docking_jobs': 'docking_100'}.get(exc.resource)
    # A plan that includes none of something has not been "used up", and
    # saying so reads as a bug to the person who just hit it.
    name = exc.resource.replace('_', ' ')
    if not st.get('limit'):
        message = ('Your %s plan does not include %s. Upgrading adds them.'
                   % (tier.get('name', 'current'), name))
    else:
        message = ('You have used your %s allowance for this %s.'
                   % (name, st.get('window') or 'period'))
    return {
        'error': message,
        'code': 'limit',
        'resource': exc.resource,
        'limit': st.get('limit'),
        'used': st.get('used'),
        'plan': st.get('plan'),
        'plan_name': tier.get('name'),
        'resets_at': _iso(st.get('resets_at')),
        'upgrade': ({'plan': nxt, 'name': upgrade['name'],
                     'price_monthly': upgrade['price_monthly'],
                     'gives': upgrade.get(entitlements.LIMIT_FIELDS[exc.resource][0])}
                    if upgrade else None),
        'overage': (dict(pricing.OVERAGE_PACKS[pack], id=pack) if pack else None),
    }


def metered(resource, units=1, tool=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = current_user()
            ident = meter_ident(user)
            try:
                entitlements.check(resource, ident, user=user, units=units)
            except entitlements.LimitExceeded as exc:
                return jsonify(limit_payload(exc)), 429
            except entitlements.MeterUnavailable as exc:
                # Deny rather than serve an unmetered call that costs money.
                app.logger.warning('meter unavailable for %s: %s', resource, exc)
                return err('Usage metering is unavailable, so this request was '
                           'not run. Please try again shortly.', 503)

            # A call authenticated by an API key spends the API allowance as
            # well as the tool's own, and is refused when that allowance is
            # gone. Checked before the work runs, like every other limit:
            # charging afterwards would let one script run a month of calls
            # before the first refusal.
            api_key_id = getattr(g, 'api_key_id', None)
            if api_key_id:
                try:
                    entitlements.check(entitlements.API_CALLS, ident, user=user)
                except entitlements.LimitExceeded as exc:
                    return jsonify(limit_payload(exc)), 429
                except entitlements.MeterUnavailable as exc:
                    app.logger.warning('meter unavailable for api_calls: %s', exc)
                    return err('Usage metering is unavailable, so this request '
                               'was not run. Please try again shortly.', 503)

            out = fn(*args, **kwargs)

            # Only a successful call consumes the allowance.
            status = out[1] if isinstance(out, tuple) and len(out) > 1 else 200
            if status < 400:
                try:
                    entitlements.record(resource, ident, user=user, units=units,
                                        tool=tool or request.path)
                except Exception:
                    app.logger.warning('could not record usage for %s', resource)
                if api_key_id:
                    try:
                        entitlements.record(entitlements.API_CALLS, ident, user=user,
                                            tool=tool or request.path)
                        with db.connect() as conn:
                            apikeys.note_use(conn, api_key_id)
                    except Exception:
                        app.logger.warning('could not record api call')
            return out
        return wrapper
    return decorator


@app.route('/usage', methods=['GET'])
def usage():
    """Every metered resource for the caller, for the meter in the UI."""
    user = current_user()
    try:
        return jsonify(entitlements.summary(meter_ident(user), user=user))
    except db.DatabaseUnavailable as e:
        return err(f'Database unavailable: {e}', 503)


def _iso(v):
    return v.isoformat() if hasattr(v, 'isoformat') else (str(v) if v is not None else None)


@app.errorhandler(db.DatabaseUnavailable)
def db_unavailable(e):
    return err('The account database is temporarily unreachable. Please try again in a few seconds.', 503)


@app.errorhandler(413)
def too_large(_):
    return err('Upload too large (max 25 MB)', 413)


@app.route('/<path:_routes>', methods=['OPTIONS'])
def options_handler(_routes):
    return make_response('', 204)


# ── Status ───────────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'uptime': round(time.time() - STARTED_AT),
        'models': _models_state,
        'models_in_memory': models.loaded(),
        'rss_mb': models.rss_mb(),
        'docking': docking.DOCKING_AVAILABLE,
        'database': 'postgres' if db.IS_POSTGRES else 'sqlite',
        'persistent_storage': db.IS_POSTGRES,
    })


# ── Bert (research agent) ───────────────────────────────────────────────────
# Bert orchestrates the platform's own tools from a plain-language request.
# The Anthropic key is read from the server environment; a caller may instead
# send their own key, which is used for that request only and never stored.

def _bert_key():
    """A caller-supplied Anthropic key, if any. Never logged, never persisted."""
    key = (request.headers.get('X-Anthropic-Key') or '').strip()
    return key if key.startswith('sk-') else ''


@app.route('/bert/status', methods=['GET'])
def bert_status():
    user = current_user()
    out = bert.status(user['id'] if user else None,
                      docking.client_id(request), docking.client_ip(request))
    # The UI renders the mode picker from this, so Lite/Standard/Max and what
    # each costs against the allowance are never typed into a template.
    out['modes'] = [{'id': key, 'label': cfg['label'], 'blurb': cfg['blurb'],
                     'turns': pricing.mode_turn_cost(key)}
                    for key, cfg in pricing.MODES.items()]
    out['default_mode'] = pricing.DEFAULT_MODE
    return jsonify(out)


def _record_bert_usage(user, ident, units, large=False):
    """Called by bert.run once a turn has actually reached the model."""
    try:
        entitlements.record(entitlements.BERT, ident, user=user, units=units,
                            tool='bert')
        if large:
            entitlements.record(entitlements.BERT_LARGE, ident, user=user,
                                units=1, tool='bert_max')
    except Exception:
        app.logger.warning('could not record bert usage')


def _persist_turn(stream, user, data, history, mode):
    """Save a Bert turn as it streams.

    The user's message is written before the stream opens, so a question
    survives even if the browser is closed mid-answer. The reply is
    accumulated from the events the client already receives and written when
    the stream ends, including when it ends early: a half-finished answer is
    still worth keeping, and losing a docking run because a tab closed is
    exactly the complaint Phase 8 exists to fix.

    Nothing here may break the stream. A storage failure must not cost
    somebody an answer they have already been billed for.
    """
    conv_id = data.get('conversation_id')
    last_user = ''
    for m in reversed(history):
        if isinstance(m, dict) and m.get('role') == 'user':
            last_user = m.get('content') or ''
            if isinstance(last_user, list):           # content blocks
                last_user = ' '.join(b.get('text', '') for b in last_user
                                     if isinstance(b, dict))
            break

    try:
        with db.connect() as conn:
            plan = _plan_of(user)
            if conv_id:
                # Resuming a conversation the plan now shows as read-only must
                # not fail the turn: the answer still gets written, to a new
                # conversation, and the SSE 'conversation' event moves the
                # browser onto it. Dropping the reply would be the worse bug.
                if int(conv_id) in library.locked_conversations(
                        conn, user['id'], plan):
                    conv_id = None
            if not conv_id:
                conv_id = library.create_conversation(
                    conn, user['id'], library.title_from(last_user),
                    mode or pricing.DEFAULT_MODE)
            if last_user:
                library.append_message(conn, user['id'], conv_id, 'user', last_user)
    except Exception as exc:                          # noqa: BLE001
        app.logger.warning('conversation open failed: %s', exc)
        conv_id = None

    def wrapped():
        text_parts, tool_calls = [], []
        if conv_id:
            yield bert._sse('conversation', {'id': conv_id})
        try:
            for chunk in stream:
                if conv_id:
                    library.collect_sse(chunk, text_parts, tool_calls)
                yield chunk
        finally:
            if conv_id and (text_parts or tool_calls):
                try:
                    with db.connect() as conn:
                        library.append_message(
                            conn, user['id'], conv_id, 'assistant',
                            ''.join(text_parts), tool_calls or None)
                except Exception as exc:              # noqa: BLE001
                    app.logger.warning('conversation save failed: %s', exc)

    return wrapped()


@app.route('/bert/chat', methods=['POST'])
def bert_chat():
    data = body()
    history = data.get('messages')
    if not isinstance(history, list) or not history:
        return err('messages must be a non-empty list')
    if len(json.dumps(history)) > 400_000:
        return err('That conversation is too long. Start a new one.')

    user = current_user()
    ident = meter_ident(user)
    mode = (data.get('mode') or '').strip().lower()
    units = pricing.mode_turn_cost(mode if mode in pricing.MODES else pricing.DEFAULT_MODE)
    # Checked before the stream opens: once SSE has started there is no way
    # to answer with a 429. Recorded after the turn reaches the model.
    try:
        entitlements.check(entitlements.BERT, ident, user=user, units=units)
        if mode == 'max':
            # Max has its own allowance, which the free tier sets to zero.
            # Without this check a free account could spend its whole
            # allowance on the most expensive model.
            entitlements.check(entitlements.BERT_LARGE, ident, user=user)
    except entitlements.LimitExceeded as exc:
        return jsonify(limit_payload(exc)), 429
    except entitlements.MeterUnavailable as exc:
        app.logger.warning('bert meter unavailable: %s', exc)
        return err('Usage metering is unavailable, so this request was not run. '
                   'Please try again shortly.', 503)

    # The largest model is opt-in per request and is metered at a higher rate,
    # so it cannot be the silent default again.
    stream = bert.run(history,
                       user_id=user['id'] if user else None,
                       client_id=docking.client_id(request),
                       ip=docking.client_ip(request),
                       user_key=_bert_key(),
                       want_large=bool(data.get('large')),
                       mode=data.get('mode'),
                       on_billed=lambda n=units, m=mode: _record_bert_usage(
                           user, ident, n, large=(m == 'max')))

    if user:
        stream = _persist_turn(stream, user, data, history, mode)

    return Response(stream, mimetype='text/event-stream', headers={
        'Cache-Control': 'no-cache, no-transform',
        'X-Accel-Buffering': 'no',       # tell any proxy not to buffer the stream
        'Connection': 'keep-alive',
    })


# ── Auth ─────────────────────────────────────────────────────────────────────

def _issue_token(conn, user_id):
    token = secrets.token_urlsafe(32)
    conn.execute('INSERT INTO tokens (token, user_id) VALUES (?, ?)', (token, user_id))
    return token


@app.route('/register', methods=['POST'])
def register():
    data = body()
    username = str(data.get('username', '')).strip().lower()
    password = str(data.get('password', ''))
    if len(username) < 3 or len(username) > 60:
        return err('Username must be 3–60 characters')
    if not all(c.isalnum() or c in '._-@' for c in username):
        return err('Username may only contain letters, numbers and . _ - @')
    if len(password) < 8:
        return err('Password must be at least 8 characters')
    try:
        with db.connect() as conn:
            if conn.one('SELECT id FROM users WHERE lower(username) = ?', (username,)):
                return err('That username is already taken', 409)
            uid = conn.insert('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                              (username, generate_password_hash(password)))
            token = _issue_token(conn, uid)
    except Exception as e:
        if db.is_integrity_error(e):
            return err('That username is already taken', 409)
        raise
    return jsonify({'success': True, 'token': token, 'username': username, 'is_admin': is_admin_name(username)})


@app.route('/login', methods=['POST'])
def login():
    data = body()
    username = str(data.get('username', '')).strip().lower()
    password = str(data.get('password', ''))
    with db.connect() as conn:
        user = conn.one('SELECT id, username, password_hash FROM users WHERE lower(username) = ?', (username,))
        if not user or not check_password_hash(user['password_hash'], password):
            return err('Invalid username or password', 401)
        token = _issue_token(conn, user['id'])
    username = user['username']
    return jsonify({'token': token, 'username': username, 'is_admin': is_admin_name(username)})


@app.route('/logout', methods=['POST'])
def logout():
    auth = request.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        with db.connect() as conn:
            conn.execute('DELETE FROM tokens WHERE token = ?', (auth[7:],))
    return jsonify({'success': True})


@app.route('/me', methods=['GET'])
@login_required
def me(user):
    with db.connect() as conn:
        counts = conn.all('SELECT kind, COUNT(*) AS n FROM items WHERE user_id = ? GROUP BY kind', (user['id'],))
        frags = conn.one('SELECT COUNT(*) AS n FROM fragment_library WHERE user_id = ?', (user['id'],))
    stats = {r['kind']: r['n'] for r in counts}
    stats['library'] = frags['n'] if frags else 0
    return jsonify({'username': user['username'], 'is_admin': is_admin_name(user['username']), 'created_at': _iso(user.get('created_at')), 'stats': stats,
                    'persistent_storage': db.IS_POSTGRES,
                    'train_consent': bool(user.get('train_consent'))})


@app.route('/account/password', methods=['POST'])
@login_required
def change_password(user):
    data = body()
    with db.connect() as conn:
        row = conn.one('SELECT password_hash FROM users WHERE id = ?', (user['id'],))
        if not check_password_hash(row['password_hash'], str(data.get('current', ''))):
            return err('Current password is incorrect', 403)
        new = str(data.get('new', ''))
        if len(new) < 8:
            return err('New password must be at least 8 characters')
        conn.execute('UPDATE users SET password_hash = ? WHERE id = ?', (generate_password_hash(new), user['id']))
    return jsonify({'success': True})


@app.route('/account', methods=['DELETE'])
@login_required
def delete_account(user):
    """Permanently delete the signed-in account and all of its data (password required)."""
    data = body()
    with db.connect() as conn:
        row = conn.one('SELECT password_hash FROM users WHERE id = ?', (user['id'],))
        if not row or not check_password_hash(row['password_hash'], str(data.get('password', ''))):
            return err('Password is incorrect', 403)
        for table in ('tokens', 'items', 'fragment_library'):
            conn.execute(f'DELETE FROM {table} WHERE user_id = ?', (user['id'],))
        conn.execute('DELETE FROM users WHERE id = ?', (user['id'],))
    return jsonify({'success': True})


# ── Admin ("master" account) ────────────────────────────────────────────────

def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            return err('Not authenticated', 401)
        if not is_admin_name(user['username']):
            return err('Admin access required', 403)
        return fn(user, *args, **kwargs)
    return wrapper


@app.route('/admin/overview', methods=['GET'])
@admin_required
def admin_overview(user):
    with db.connect() as conn:
        users = conn.all('SELECT u.id, u.username, u.created_at, '
                         '(SELECT COUNT(*) FROM items i WHERE i.user_id = u.id) AS items, '
                         '(SELECT COUNT(*) FROM fragment_library f WHERE f.user_id = u.id) AS fragments '
                         'FROM users u ORDER BY u.created_at DESC, u.id DESC')
        kinds = conn.all('SELECT kind, COUNT(*) AS n FROM items GROUP BY kind')
        recent = conn.all('SELECT i.id, i.kind, i.name, i.created_at, u.username FROM items i '
                          'JOIN users u ON u.id = i.user_id ORDER BY i.created_at DESC, i.id DESC LIMIT 25')
    return jsonify({
        'users': [{**u, 'created_at': _iso(u['created_at']), 'is_admin': is_admin_name(u['username'])} for u in users],
        'items_by_kind': {k['kind']: k['n'] for k in kinds},
        'recent_items': [{**r, 'created_at': _iso(r['created_at'])} for r in recent],
        'server': {'uptime': round(time.time() - STARTED_AT), 'database': 'postgres' if db.IS_POSTGRES else 'sqlite',
                   'persistent_storage': db.IS_POSTGRES, 'models_in_memory': models.loaded(), 'rss_mb': models.rss_mb()},
    })


@app.route('/admin/users/<int:user_id>', methods=['DELETE'])
@admin_required
def admin_delete_user(user, user_id):
    if user_id == user['id']:
        return err('You cannot delete your own admin account')
    with db.connect() as conn:
        target = conn.one('SELECT username FROM users WHERE id = ?', (user_id,))
        if not target:
            return err('User not found', 404)
        if is_admin_name(target['username']):
            return err('Admin accounts cannot be deleted here')
        for table in ('tokens', 'items', 'fragment_library'):
            conn.execute(f'DELETE FROM {table} WHERE user_id = ?', (user_id,))
        conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
    return jsonify({'success': True})


# ── Workspace items (saved work per account) ─────────────────────────────────

def _item_row(r, include_data=False):
    out = {'id': r['id'], 'kind': r['kind'], 'name': r['name'], 'summary': r.get('summary'),
           'created_at': _iso(r.get('created_at')), 'updated_at': _iso(r.get('updated_at'))}
    if include_data:
        try:
            out['data'] = json.loads(r['data']) if r.get('data') else None
        except ValueError:
            out['data'] = None
    return out


@app.route('/items', methods=['GET'])
@login_required
def list_items(user):
    kind = request.args.get('kind')
    with db.connect() as conn:
        if kind:
            rows = conn.all('SELECT id, kind, name, summary, created_at, updated_at FROM items '
                            'WHERE user_id = ? AND kind = ? ORDER BY updated_at DESC, id DESC', (user['id'], kind))
        else:
            rows = conn.all('SELECT id, kind, name, summary, created_at, updated_at FROM items '
                            'WHERE user_id = ? ORDER BY updated_at DESC, id DESC', (user['id'],))
    return jsonify({'items': [_item_row(r) for r in rows]})


def _validate_item(data, partial=False):
    kind = data.get('kind')
    if not partial and kind not in ITEM_KINDS:
        return None, 'Unknown item kind'
    name = str(data.get('name', '')).strip()[:120]
    if not partial and not name:
        return None, 'Name is required'
    payload = json.dumps(data.get('data')) if 'data' in data else None
    if payload and len(payload) > MAX_ITEM_BYTES:
        return None, 'Item too large to save (max 6 MB)'
    summary = data.get('summary')
    summary = json.dumps(summary)[:2000] if isinstance(summary, (dict, list)) else (str(summary)[:2000] if summary else None)
    return {'kind': kind, 'name': name, 'data': payload, 'summary': summary}, None


@app.route('/items', methods=['POST'])
@login_required
def create_item(user):
    item, e = _validate_item(body())
    if e:
        return err(e)
    with db.connect() as conn:
        n = conn.one('SELECT COUNT(*) AS n FROM items WHERE user_id = ?', (user['id'],))['n']
        if n >= 1000:
            return err('Workspace is full (1000 items). Delete some items first.', 409)
        # Storage is accounted on write. Over the cap a new save is refused and
        # the reason is said plainly; existing work is never touched.
        size = library.item_bytes(item['name'], item['summary'], item['data'])
        state = library.storage_state(conn, user['id'], _plan_of(user))
        if state['limit'] is not None and state['used'] + size > state['limit']:
            return jsonify({
                'error': 'Saving this would put you over your storage limit.',
                'used': state['used'], 'limit': state['limit'],
                'needed': size, 'plan': state['plan'], 'upgrade': '/pricing',
            }), 402
        iid = conn.insert('INSERT INTO items (user_id, kind, name, summary, data, bytes) '
                          'VALUES (?, ?, ?, ?, ?, ?)',
                          (user['id'], item['kind'], item['name'], item['summary'],
                           item['data'], size))
    return jsonify({'success': True, 'id': iid})


@app.route('/items/<int:item_id>', methods=['GET'])
@login_required
def get_item(user, item_id):
    with db.connect() as conn:
        r = conn.one('SELECT * FROM items WHERE id = ? AND user_id = ?', (item_id, user['id']))
    if not r:
        return err('Not found', 404)
    return jsonify(_item_row(r, include_data=True))


@app.route('/items/<int:item_id>', methods=['PUT'])
@login_required
def update_item(user, item_id):
    item, e = _validate_item(body(), partial=True)
    if e:
        return err(e)
    sets, params = ['updated_at = CURRENT_TIMESTAMP'], []
    for col in ('name', 'summary', 'data'):
        if item[col]:
            sets.append(f'{col} = ?')
            params.append(item[col])
    with db.connect() as conn:
        # Recompute the stored size from the row as it will be, so an edit
        # that grows an artifact is not free storage.
        existing = conn.one('SELECT name, summary, data FROM items '
                            'WHERE id = ? AND user_id = ?', (item_id, user['id']))
        if existing:
            merged = {c: (item[c] if item[c] else existing.get(c))
                      for c in ('name', 'summary', 'data')}
            sets.append('bytes = ?')
            params.append(library.item_bytes(merged['name'], merged['summary'],
                                             merged['data']))
        cur = conn.execute(f'UPDATE items SET {", ".join(sets)} WHERE id = ? AND user_id = ?',
                           (*params, item_id, user['id']))
        if cur.rowcount == 0:
            return err('Not found', 404)
    return jsonify({'success': True})


@app.route('/items/<int:item_id>', methods=['DELETE'])
@login_required
def delete_item(user, item_id):
    with db.connect() as conn:
        conn.execute('DELETE FROM items WHERE id = ? AND user_id = ?', (item_id, user['id']))
    return jsonify({'success': True})


# ── Fragment library (kept for the fragmentation/combine pages) ──────────────

@app.route('/save_fragment', methods=['POST'])
@login_required
def save_fragment(user):
    data = body()
    smiles = data.get('smiles')
    if not smiles:
        return err('SMILES required')
    props = data.get('props')
    if isinstance(props, (dict, list)):
        props = json.dumps(props)
    with db.connect() as conn:
        if conn.one('SELECT id FROM fragment_library WHERE user_id = ? AND smiles = ?', (user['id'], smiles)):
            return err('Fragment already in library', 409)
        conn.execute('INSERT INTO fragment_library (user_id, smiles, img_data, props) VALUES (?, ?, ?, ?)',
                     (user['id'], smiles, data.get('img'), props))
    return jsonify({'success': True})


@app.route('/get_fragments', methods=['GET'])
@login_required
def get_fragments(user):
    with db.connect() as conn:
        rows = conn.all('SELECT smiles, img_data, props, created_at FROM fragment_library '
                        'WHERE user_id = ? ORDER BY created_at DESC, id DESC', (user['id'],))
    return jsonify({'fragments': [{'smiles': r['smiles'], 'img': r['img_data'], 'props': r['props'],
                                   'created_at': _iso(r['created_at'])} for r in rows]})


@app.route('/delete_fragment', methods=['DELETE'])
@login_required
def delete_fragment(user):
    with db.connect() as conn:
        conn.execute('DELETE FROM fragment_library WHERE user_id = ? AND smiles = ?', (user['id'], body().get('smiles')))
    return jsonify({'success': True})


# ── Molecule utilities ───────────────────────────────────────────────────────

def _smiles_mol():
    return mol_from_smiles(body().get('smiles'))


@app.route('/analyze', methods=['POST'])
def analyze_route():
    try:
        mol = _smiles_mol()
        return jsonify({'properties': analyze(mol), 'svg': depict_svg(mol)})
    except ChemError as e:
        return err(str(e))


@app.route('/depict', methods=['POST'])
def depict_route():
    try:
        data = body()
        mol = _smiles_mol()
        svg = depict_svg(mol, int(data.get('width', 420)), int(data.get('height', 320)), dark=bool(data.get('dark')))
        return Response(svg, mimetype='image/svg+xml')
    except ChemError as e:
        return err(str(e))


@app.route('/get_3d_structure', methods=['POST'])
def get_3d_structure_route():
    try:
        mol = embed_3d(_smiles_mol())
        return jsonify({'pdb': Chem.MolToPDBBlock(mol), 'sdf': Chem.MolToMolBlock(mol)})
    except ChemError as e:
        return err(str(e))


@app.route('/get_2d_structure', methods=['POST'])
def get_2d_structure_route():
    try:
        mol = _smiles_mol()
    except ChemError as e:
        return err(str(e))
    import io
    buf = io.BytesIO()
    Draw.MolToImage(mol, size=(400, 300)).save(buf, format='PNG')
    buf.seek(0)
    return send_file(buf, mimetype='image/png')


@app.route('/download_pdb', methods=['POST'])
def download_pdb():
    try:
        mol = embed_3d(_smiles_mol())
    except ChemError as e:
        return err(str(e))
    filename = os.path.basename(str(body().get('filename') or 'structure.pdb'))
    return Response(Chem.MolToPDBBlock(mol), mimetype='chemical/x-pdb',
                    headers={'Content-Disposition': f'attachment; filename="{filename}"'})


# ── Molecule builder (force fields) ──────────────────────────────────────────

@app.route('/builder/from_smiles', methods=['POST'])
def builder_from_smiles():
    try:
        mol = embed_3d(_smiles_mol())
        out = mol_to_builder_json(mol)
        out['properties'] = analyze(Chem.RemoveHs(mol))
        return jsonify(out)
    except ChemError as e:
        return err(str(e))


@app.route('/builder/optimize', methods=['POST'])
@metered(entitlements.PREDICTION, tool='optimize')
def builder_optimize():
    data = body()
    try:
        mol = mol_from_atoms(data.get('atoms'), data.get('bonds'))
        steps = max(10, min(int(data.get('steps', 2000)), 10000))
        result = optimize_geometry(mol, data.get('forcefield', 'MMFF94'), steps, int(data.get('frames', 30)))
        result.update(mol_to_builder_json(mol))
        try:
            result['properties'] = analyze(Chem.RemoveHs(mol))
        except Exception:
            result['properties'] = None
        return jsonify(result)
    except ChemError as e:
        return err(str(e))


@app.route('/builder/conformers', methods=['POST'])
@metered(entitlements.PREDICTION, tool='conformers')
def builder_conformers():
    data = body()
    try:
        if data.get('atoms'):
            mol = mol_from_atoms(data['atoms'], data.get('bonds'))
        else:
            mol = _smiles_mol()
        if Chem.RemoveHs(mol).GetNumHeavyAtoms() > 80:
            return err('Conformer search is limited to 80 heavy atoms')
        return jsonify(conformer_search(mol, data.get('n', 10), data.get('forcefield', 'MMFF94')))
    except ChemError as e:
        return err(str(e))


@app.route('/builder/export', methods=['POST'])
def builder_export_route():
    data = body()
    try:
        mol = mol_from_atoms(data.get('atoms'), data.get('bonds'))
        return jsonify({'text': builder_export(mol, data.get('format', 'sdf'))})
    except ChemError as e:
        return err(str(e))


# ── Fragment prediction & combination ────────────────────────────────────────

def _fragment_payload(smiles, protein):
    detail = predict_fragment_detailed(smiles, protein)
    cleaned = cleanup_molecule_rdkit(detail['fragment'])
    if not cleaned:
        return None, detail
    return cleaned, detail


@app.route('/predict_fragment', methods=['POST'])
@metered(entitlements.PREDICTION, tool='predict_fragment')
def predict_fragment():
    data = body()
    smiles, protein = data.get('smiles'), data.get('protein')
    if not smiles or Chem.MolFromSmiles(smiles) is None:
        return err('Please enter a valid SMILES string')
    cleaned, detail = _fragment_payload(smiles, protein)
    if not cleaned:
        return err('The model output could not be corrected into a valid fragment — try another molecule')
    try:
        frag_mol = embed_3d(mol_from_smiles(cleaned))
        pdb = Chem.MolToPDBBlock(frag_mol)
    except ChemError:
        pdb = None
    return jsonify({'fragment_smiles': cleaned, 'pdb': pdb, 'properties': calculate_properties(cleaned),
                    'analysis': analyze(mol_from_smiles(cleaned)), 'input_analysis': analyze(mol_from_smiles(smiles)),
                    'raw_output': detail['raw'], 'corrected': detail['corrected'],
                    'correction': detail['correction'], 'protein': protein})


@app.route('/batch_fragment', methods=['POST'])
@metered(entitlements.PREDICTION, tool='batch_fragment')
def batch_fragment():
    data = body()
    smiles_list = data.get('smiles_list', [])
    if not smiles_list:
        return err('No SMILES provided')
    if len(smiles_list) > 50:
        return err('Maximum 50 SMILES per batch')
    results = []
    for s in smiles_list:
        s = str(s).strip()
        try:
            cleaned, detail = _fragment_payload(s, data.get('protein'))
            if cleaned:
                results.append({'input_smiles': s, 'fragment_smiles': cleaned, 'properties': calculate_properties(cleaned),
                                'corrected': detail['corrected'], 'error': None})
            else:
                results.append({'input_smiles': s, 'fragment_smiles': None, 'properties': None,
                                'error': 'Failed to generate fragment'})
        except Exception as e:
            results.append({'input_smiles': s, 'fragment_smiles': None, 'properties': None, 'error': str(e)})
    return jsonify({'results': results})


@app.route('/combine', methods=['POST'])
@metered(entitlements.PREDICTION, tool='combine')
def combine():
    data = body()
    s1, s2 = str(data.get('smiles1') or ''), str(data.get('smiles2') or '')
    if Chem.MolFromSmiles(s1) is None or Chem.MolFromSmiles(s2) is None:
        return jsonify({'success': False, 'error': 'Both fragments must be valid SMILES'}), 400
    try:
        seen, out = set(), []
        for smi in combine_fragments(s1, s2):
            if smi in seen:
                continue
            seen.add(smi)
            mol = Chem.MolFromSmiles(smi)
            out.append({'smiles': smi, 'properties': calculate_properties(smi),
                        'analysis': analyze(mol) if mol else None})
        return jsonify({'success': True, 'combined_smiles': out})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


# ── Drug classification ──────────────────────────────────────────────────────

@app.route('/classify_smiles', methods=['POST'])
@metered(entitlements.PREDICTION, tool='classify_smiles')
def classify_smiles():
    smiles = body().get('smiles')
    if not smiles:
        return err('No SMILES string provided')
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return err('Please enter a valid SMILES string')
    try:
        result = classify_detailed(smiles)
        result['analysis'] = analyze(mol)
        return jsonify(result)
    except Exception as e:
        return err(str(e), 500)


@app.route('/batch_classify', methods=['POST'])
@metered(entitlements.PREDICTION, tool='batch_classify')
def batch_classify():
    smiles_list = body().get('smiles_list', [])
    if not smiles_list:
        return err('No SMILES provided')
    if len(smiles_list) > 100:
        return err('Maximum 100 SMILES per batch')
    results = []
    for s in smiles_list:
        s = str(s).strip()
        try:
            if Chem.MolFromSmiles(s) is None:
                raise ValueError('Invalid SMILES')
            r = classify_detailed(s)
            results.append({'smiles': s, 'prediction': r['prediction'], 'raw': r['raw'], 'error': None})
        except Exception as e:
            results.append({'smiles': s, 'prediction': None, 'error': str(e)})
    return jsonify({'results': results})


@app.route('/drug_classes', methods=['GET'])
def drug_classes():
    return jsonify({'classes': drug_class_options})


# ── Docking ──────────────────────────────────────────────────────────────────

def _max_ligands(user):
    """How many ligands this plan may screen in one job.

    `ligands_per_batch` from the tier, which is what the pricing page already
    shows, so virtual screening is gated by the number a buyer was sold rather
    than by a constant invented here.
    """
    tier = pricing.TIERS.get(_plan_of(user) if user else 'free') or pricing.TIERS['free']
    return max(1, int(tier.get('ligands_per_batch') or 1))


def _dock_priority(user):
    """Which queue band this caller's plan buys.

    This is what took `docking_queue` out of pricing.UNBUILT. The queue has
    always been a priority queue; nothing read the plan, so "priority queue"
    on the Researcher and Lab tiers was struck through on the pricing page
    because a paying subscriber waited exactly as long as a free one.

    `pricing.TIERS[plan]['docking_queue']` is the single source of truth, so
    changing a tier's queue band is a config edit, not a code change here.
    """
    if not user:
        return docking.PRIORITY_FREE
    tier = pricing.TIERS.get(_plan_of(user)) or pricing.TIERS['free']
    return (docking.PRIORITY_PAID if tier.get('docking_queue') == 'priority'
            else docking.PRIORITY_FREE)


@app.route('/dock/ticket', methods=['GET'])
def dock_ticket_route():      # not `dock_ticket`: that name is the module
    """A short-lived, signed assertion of this caller's queue band.

    The docking host has no database and cannot know who is calling, so the
    API signs the band and the browser carries it over. The ticket names no
    user and grants nothing but a place in a queue; see dock_ticket.py.
    """
    user = current_user()
    band = _dock_priority(user)
    ticket = dock_ticket.issue(band)
    return jsonify({
        'ticket': ticket,
        'band': band,
        'priority': band == docking.PRIORITY_PAID,
        'available': dock_ticket.available(),
        'message': (None if dock_ticket.available() else
                    'Queue priority is not configured on this deployment, so '
                    'every job is first come, first served.'),
    })


@app.route('/dock/engines', methods=['GET'])
def dock_engines():
    """Which docking engines are installed. Mirrored from the dock service.

    The frontend asks `SB.DOCK_API` for this in production; it lives here too
    because local development points both at this service.
    """
    return jsonify(docking.engines())


@app.route('/dock', methods=['POST'])
@metered(entitlements.DOCKING, tool='dock')
def dock_submit():
    user = current_user()
    data = body()
    try:
        consensus = bool(data.get('consensus'))
        # A screen is charged per ligand against the docking allowance, not as
        # one job: twenty docks are twenty docks however they were submitted,
        # and charging one would make the screen a way round the limit.
        n_lig = len(data.get('ligands') or []) or 1
        job_id = docking.submit(data, user['id'] if user else None,
                                ip=docking.client_ip(request), cid=docking.client_id(request),
                                consensus=consensus,
                                priority=_dock_priority(user),
                                max_ligands=_max_ligands(user),
                                rate_weight=(1.5 if consensus else 1.0) * n_lig)
        return jsonify({'job_id': job_id})
    except docking.DockingError as e:
        return err(str(e))


@app.route('/dock/validate', methods=['POST'])
@metered(entitlements.DOCKING, tool='dock_validate')
def dock_validate():
    """Redock a structure's own co-crystallised ligand and measure the error.

    Production docking runs on the VPS, so the frontend normally calls this on
    `SB.DOCK_API`; it lives here too because local development points both at
    this service.
    """
    user = current_user()
    try:
        job_id, cached = redock.start(body().get('pdb_id'), body().get('exhaustiveness', 4),
                                      body().get('num_poses', 9),
                                      user_id=user['id'] if user else None,
                                      ip=docking.client_ip(request), cid=docking.client_id(request))
        return jsonify({'job_id': job_id, 'cached': cached})
    except redock.RedockError as e:
        return err(str(e))
    except docking.DockingError as e:
        return err(str(e))


@app.route('/dock/validate/<job_id>', methods=['GET'])
def dock_validate_status(job_id):
    st = redock.status(job_id)
    if not st:
        return err('Validation run not found (it may have expired or the server restarted)', 404)
    return jsonify(st)


@app.route('/dock/<job_id>', methods=['GET'])
def dock_status(job_id):
    job = docking.get_job(job_id)
    if not job:
        return err('Job not found (it may have expired or the server restarted)', 404)
    return jsonify(job)


# ── Model hub & notebooks ────────────────────────────────────────────────────

@app.route('/hf/categories', methods=['GET'])
def hf_categories():
    return jsonify({
        'categories': [{'id': k, **{kk: vv for kk, vv in v.items() if kk != 'queries'}}
                       for k, v in notebooks.CATEGORIES.items()],
        'featured': notebooks.FEATURED,
        # A list, not a dict: jsonify sorts dict keys, which would reorder the
        # tasks alphabetically and bury the default ("predict") at the bottom.
        'tasks': [{'id': k, 'label': v} for k, v in notebooks.TASKS.items()],
    })


@app.route('/hf/models', methods=['GET'])
def hf_models():
    try:
        found = notebooks.search_models(request.args.get('q', ''),
                                        request.args.get('category'),
                                        request.args.get('limit', 24))
        return jsonify({'models': found})
    except Exception as e:
        return err(f'Could not reach Hugging Face: {e}', 502)


@app.route('/notebook', methods=['POST'])
def make_notebook():
    data = body()
    try:
        nb = notebooks.build_notebook(
            model_id=data.get('model_id', ''), task=data.get('task', 'predict'),
            smiles_col=data.get('smiles_col', 'smiles'), label_col=data.get('label_col', 'label'),
            dataset_hint=data.get('dataset', 'your_data.csv'))
    except notebooks.NotebookError as e:
        return err(str(e))
    name = (data.get('model_id') or 'smileberta').split('/')[-1]
    filename = f"{name}_{data.get('task', 'predict')}.ipynb".replace(' ', '_')
    if data.get('download'):
        resp = make_response(json.dumps(nb, indent=1))
        resp.headers['Content-Type'] = 'application/x-ipynb+json'
        resp.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
        return resp
    return jsonify({'notebook': nb, 'filename': filename})


# ── Model feedback ───────────────────────────────────────────────────────────
# Signal for improving the fragment model. Nothing is recorded unless the person
# deliberately rates a prediction *and* has opted in, because the molecule they
# were working on is the sensitive part — some of it is unpublished.

FEEDBACK_TOOLS = {'fragmentation', 'drug_class', 'combine', 'admet'}
FEEDBACK_VERDICTS = {'up', 'down', 'edit'}
MAX_FEEDBACK_FIELD = 4000


def _clip(v, n=MAX_FEEDBACK_FIELD):
    if v is None:
        return None
    s = str(v).strip()
    return s[:n] if s else None


@app.route('/feedback', methods=['POST'])
def submit_feedback():
    data = body()
    tool = str(data.get('tool', '')).strip()
    verdict = str(data.get('verdict', '')).strip()
    if tool not in FEEDBACK_TOOLS:
        return err('Unknown tool')
    if verdict not in FEEDBACK_VERDICTS:
        return err('Verdict must be up, down or edit')

    user = current_user()
    # Consent: signed-in users set it on their account; anonymous users confirm
    # it in the browser and send it with the rating. Either way it is explicit.
    if user:
        consented = bool(user.get('train_consent'))
    else:
        consented = data.get('consent') is True
    if not consented:
        return err('Feedback needs consent to store the molecule you were working on', 403)

    corrected = _clip(data.get('corrected'))
    if verdict == 'edit' and not corrected:
        return err('A corrected structure is required for an edit')
    # A correction is only useful if it is a real structure.
    if corrected:
        try:
            mol_from_smiles(corrected)
        except ChemError as e:
            return err(f'Corrected structure is not valid: {e}')

    row = (user['id'] if user else None,
           _clip(docking.client_id(request), 64),
           tool, verdict,
           _clip(data.get('input_smiles')), _clip(data.get('output_smiles')),
           corrected, _clip(data.get('target'), 200), _clip(data.get('note'), 1000),
           json.dumps(data.get('meta'))[:MAX_FEEDBACK_FIELD] if data.get('meta') else None)
    try:
        with db.connect() as conn:
            conn.execute(
                'INSERT INTO feedback (user_id, client_id, tool, verdict, input_smiles, '
                'output_smiles, corrected, target, note, meta) VALUES (?,?,?,?,?,?,?,?,?,?)', row)
    except db.DatabaseUnavailable as e:
        return err(f'Database unavailable: {e}', 503)
    return jsonify({'ok': True})


@app.route('/account/consent', methods=['POST'])
@login_required
def set_consent(user):
    want = bool(body().get('train_consent'))
    try:
        with db.connect() as conn:
            conn.execute('UPDATE users SET train_consent = ? WHERE id = ?', (1 if want else 0, user['id']))
    except db.DatabaseUnavailable as e:
        return err(f'Database unavailable: {e}', 503)
    return jsonify({'train_consent': want})


# ── Phase 10: business metrics ───────────────────────────────────────────────


@app.route('/admin/metrics', methods=['GET'])
@admin_required
def admin_metrics(user):
    """Signups, activation, retention, revenue, churn and margin.

    Every figure is computed from rows that exist. Where one cannot be
    computed it comes back as null, which the page renders as "no data yet"
    rather than as a zero that reads like a measurement.
    """
    with db.connect() as conn:
        return jsonify(metrics.summary(conn))


# ── Phase 9: Academy ─────────────────────────────────────────────────────────
# Course content is read from disk. Only progress is stored. Question answers
# are never sent to the client: grading happens here.


def _academy_unlocked(user):
    """Free accounts get the first unit of every course, so anyone can start."""
    if not user:
        return False
    return _plan_of(user) in ('researcher', 'lab')


@app.route('/academy', methods=['GET'])
def academy_list():
    user = current_user()
    unlocked = _academy_unlocked(user)
    courses = [academy.public_course(c, unlocked) for c in academy.load_all()]
    out = {'courses': courses, 'unlocked': unlocked,
           'plan': _plan_of(user) if user else None}
    if user:
        with db.connect() as conn:
            out['progress'] = {c['slug']: academy.course_progress(conn, user['id'], c)
                               for c in academy.load_all()}
            out['certificates'] = academy.certificates(conn, user['id'])
    return jsonify(out)


@app.route('/academy/<course_slug>', methods=['GET'])
def academy_course(course_slug):
    c = academy.course(course_slug)
    if not c:
        return err('No such course.', 404)
    user = current_user()
    out = academy.public_course(c, _academy_unlocked(user))
    out['intro'] = c['intro']
    if user:
        with db.connect() as conn:
            out['progress'] = academy.course_progress(conn, user['id'], c)
    return jsonify(out)


@app.route('/academy/<course_slug>/<unit_slug>', methods=['GET'])
def academy_unit(course_slug, unit_slug):
    c, u = academy.unit(course_slug, unit_slug)
    if not c or not u:
        return err('No such unit.', 404)
    user = current_user()
    index = [x['slug'] for x in c['units']].index(unit_slug)
    if index > 0 and not _academy_unlocked(user):
        return jsonify({
            'error': 'The first unit of every course is free. The rest need a plan.',
            'locked': True, 'course': c['slug'], 'unit': u['slug'],
            'upgrade': '/pricing',
        }), 402
    out = academy.public_unit(u)
    out['course'] = {'slug': c['slug'], 'title': c['title']}
    out['index'] = index
    out['total'] = len(c['units'])
    nxt = c['units'][index + 1]['slug'] if index + 1 < len(c['units']) else None
    out['next'] = nxt
    out['prev'] = c['units'][index - 1]['slug'] if index > 0 else None
    if user:
        with db.connect() as conn:
            academy.mark_read(conn, user['id'], c['slug'], u['slug'])
    return jsonify(out)


@app.route('/academy/<course_slug>/<unit_slug>/check', methods=['POST'])
def academy_check(course_slug, unit_slug):
    c, u = academy.unit(course_slug, unit_slug)
    if not c or not u:
        return err('No such unit.', 404)
    user = current_user()
    index = [x['slug'] for x in c['units']].index(unit_slug)
    if index > 0 and not _academy_unlocked(user):
        return err('That unit is not unlocked on your plan.', 402)
    # The connection and the user let practical items check that the student
    # really ran the tool, instead of trusting a typed number. An anonymous
    # submission has no runs to look up, so has_run returns None and nobody
    # is blocked: the first unit of each course is open to signed-out
    # visitors and must stay answerable.
    with db.connect() as conn:
        result = academy.grade(u, body().get('answers') or {},
                               conn=conn, user_id=(user or {}).get('id'))
    if user:
        with db.connect() as conn:
            academy.record_attempt(conn, user['id'], c['slug'], u['slug'], result)
    return jsonify(result)


@app.route('/academy/<course_slug>/mastery', methods=['GET'])
@login_required
def academy_mastery(user, course_slug):
    c = academy.course(course_slug)
    if not c:
        return err('No such course.', 404)
    if not _academy_unlocked(user):
        return jsonify({'error': 'The mastery test and certificates need a plan.',
                        'locked': True, 'upgrade': '/pricing'}), 402
    return jsonify(academy.public_mastery(c))


@app.route('/academy/<course_slug>/mastery', methods=['POST'])
@login_required
def academy_mastery_submit(user, course_slug):
    c = academy.course(course_slug)
    if not c:
        return err('No such course.', 404)
    if not _academy_unlocked(user):
        return jsonify({'error': 'The mastery test and certificates need a plan.',
                        'locked': True, 'upgrade': '/pricing'}), 402
    with db.connect() as conn:
        result = academy.grade_mastery(c, body().get('answers') or {},
                                       conn=conn, user_id=(user or {}).get('id'))
    if result['passed']:
        with db.connect() as conn:
            result['certificate'] = academy.issue_certificate(
                conn, user['id'], c['slug'], result['score'])
    return jsonify(result)


@app.route('/academy/certificates', methods=['GET'])
@login_required
def academy_my_certificates(user):
    with db.connect() as conn:
        rows = academy.certificates(conn, user['id'])
    for r in rows:
        found = academy.course(r['course'])
        r['title'] = found['title'] if found else r['course']
        r['percent'] = round(100 * float(r['score']))
    return jsonify({'certificates': rows})


@app.route('/certificate/<code>', methods=['GET'])
def academy_verify(code):
    """Public verification. No authentication: that is the point of it."""
    with db.connect() as conn:
        found = academy.verify_certificate(conn, code)
    if not found:
        return err('No certificate with that code.', 404)
    return jsonify(found)


# ── Phase 8: conversations, prompts, projects, storage ───────────────────────


def _lib_error(e):
    return err(str(e), 400)


def _plan_of(user):
    """The plan name, for the Phase 8 caps and the Academy gate.

    This asks get_entitlements, which is the documented single source of
    truth. It used to call entitlements.state(user['id']), whose first
    parameter is a resource rather than a user id: that raised TypeError on
    every call and the except below turned it into 'free' for everybody,
    paying subscribers included. A Researcher was silently held to free
    storage, three conversations and the first unit of each course.

    The fallback stays, because a lookup failure must not 500 a page, but it
    is logged: returning 'free' for someone who paid is wrong, and a silent
    wrong answer here is what hid the original bug.
    """
    if not user:
        return 'free'
    try:
        return entitlements.get_entitlements(user_id=user['id'])['plan'] or 'free'
    except Exception as exc:                              # noqa: BLE001
        app.logger.warning('plan lookup failed for user %s: %s',
                           user.get('id'), exc)
        return 'free'


@app.route('/conversations', methods=['GET'])
@login_required
def conversations_list(user):
    with db.connect() as conn:
        rows = library.list_conversations(conn, user['id'],
                                          query=request.args.get('q'))
        plan = _plan_of(user)
        keep = library.conversation_limit(plan)
    # Over the free cap the older conversations are shown but marked, never
    # deleted. The brief is explicit that nothing disappears without warning.
    if keep is not None:
        for i, row in enumerate(rows):
            row['locked'] = i >= keep
    return jsonify({'conversations': rows, 'kept': keep, 'plan': plan})


@app.route('/conversations', methods=['POST'])
@login_required
def conversations_create(user):
    data = body()
    with db.connect() as conn:
        try:
            cid = library.create_conversation(conn, user['id'], data.get('title'),
                                              data.get('mode', 'auto'),
                                              data.get('project_id'))
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'id': cid})


@app.route('/conversations/<int:conv_id>', methods=['GET'])
@login_required
def conversations_get(user, conv_id):
    with db.connect() as conn:
        try:
            return jsonify(library.get_conversation(conn, user['id'], conv_id))
        except library.LibraryError as e:
            return err(str(e), 404)


@app.route('/conversations/<int:conv_id>', methods=['PATCH'])
@login_required
def conversations_rename(user, conv_id):
    with db.connect() as conn:
        try:
            name = library.rename_conversation(conn, user['id'], conv_id,
                                               body().get('title'))
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'title': name})


@app.route('/conversations/<int:conv_id>', methods=['DELETE'])
@login_required
def conversations_delete(user, conv_id):
    with db.connect() as conn:
        try:
            library.delete_conversation(conn, user['id'], conv_id)
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/conversations/<int:conv_id>/messages', methods=['POST'])
@login_required
def conversations_append(user, conv_id):
    data = body()
    with db.connect() as conn:
        try:
            library.check_writable(conn, user['id'], conv_id, _plan_of(user))
            library.append_message(conn, user['id'], conv_id,
                                   data.get('role', 'user'),
                                   data.get('content', ''),
                                   data.get('tool_calls'))
        except library.ConversationLocked as e:
            return jsonify({'error': str(e), 'locked': True,
                            'plan': _plan_of(user), 'upgrade': '/pricing'}), 402
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/conversations/<int:conv_id>/export', methods=['GET'])
@login_required
def conversations_export(user, conv_id):
    with db.connect() as conn:
        try:
            md = library.export_markdown(conn, user['id'], conv_id)
        except library.LibraryError as e:
            return err(str(e), 404)
    return Response(md, mimetype='text/markdown; charset=utf-8')


@app.route('/prompts', methods=['GET'])
@login_required
def prompts_list(user):
    with db.connect() as conn:
        rows = library.list_prompts(conn, user['id'])
        plan = _plan_of(user)
    cap = (pricing.TIERS.get(plan) or pricing.TIERS['free']).get('saved_prompts')
    return jsonify({'prompts': rows, 'limit': cap, 'plan': plan,
                    'starters': [{'name': n, 'template': t,
                                  'variables': library.prompt_variables(t)}
                                 for n, t in library.STARTER_PROMPTS]})


@app.route('/prompts', methods=['POST'])
@login_required
def prompts_create(user):
    data = body()
    with db.connect() as conn:
        plan = _plan_of(user)
        cap = (pricing.TIERS.get(plan) or pricing.TIERS['free']).get('saved_prompts')
        if cap is not None:
            have = len(library.list_prompts(conn, user['id']))
            if have >= cap:
                return jsonify({
                    'error': 'You have reached the saved-prompt limit for the %s plan.'
                             % plan,
                    'limit': cap, 'used': have, 'plan': plan,
                    'upgrade': '/pricing',
                }), 402
        try:
            library.create_prompt(conn, user['id'], data.get('name'),
                                  data.get('template'))
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/prompts/<int:prompt_id>', methods=['DELETE'])
@login_required
def prompts_delete(user, prompt_id):
    with db.connect() as conn:
        try:
            library.delete_prompt(conn, user['id'], prompt_id)
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/projects', methods=['GET'])
@login_required
def projects_list(user):
    with db.connect() as conn:
        return jsonify({'projects': library.list_projects(conn, user['id'])})


@app.route('/projects', methods=['POST'])
@login_required
def projects_create(user):
    data = body()
    with db.connect() as conn:
        try:
            library.create_project(conn, user['id'], data.get('name'),
                                   data.get('description'))
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/projects/<int:project_id>', methods=['DELETE'])
@login_required
def projects_delete(user, project_id):
    with db.connect() as conn:
        try:
            library.delete_project(conn, user['id'], project_id)
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/projects/assign', methods=['POST'])
@login_required
def projects_assign(user):
    data = body()
    with db.connect() as conn:
        try:
            library.assign(conn, user['id'], data.get('project_id'),
                           data.get('kind', 'item'), data.get('id'))
        except library.LibraryError as e:
            return _lib_error(e)
    return jsonify({'ok': True})


@app.route('/storage', methods=['GET'])
@login_required
def storage_route(user):
    with db.connect() as conn:
        return jsonify(library.storage_state(conn, user['id'], _plan_of(user)))


# ── Phase 7 tools ────────────────────────────────────────────────────────────
# Every one is CPU-only or a free public API. The heavy lifting lives in
# tools_extra.py so it stays testable without Flask.

_SEARCH_LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'drug_classification_data_df.csv')


def _tool_error(e):
    return err(str(e), 400)


@app.route('/alphafold/search', methods=['POST'])
@metered(entitlements.PREDICTION, tool='alphafold_search')
def alphafold_search_route():
    """Resolve a gene or protein name to UniProt accessions."""
    try:
        return jsonify({'results': tools_extra.alphafold_lookup(body().get('query'))})
    except tools_extra.ToolError as e:
        return _tool_error(e)


@app.route('/alphafold/structure', methods=['POST'])
@metered(entitlements.PREDICTION, tool='alphafold_structure')
def alphafold_structure_route():
    """A predicted structure plus its per-residue confidence.

    Fetched from the AlphaFold database rather than predicted here: running
    AlphaFold needs a GPU, and the brief rules that out. 200M+ structures for
    no compute and no recurring cost.
    """
    try:
        return jsonify(tools_extra.alphafold_structure(body().get('accession')))
    except tools_extra.ToolError as e:
        return _tool_error(e)


@app.route('/prep/standardize', methods=['POST'])
@metered(entitlements.PREDICTION, tool='standardize')
def standardize_route():
    data = body()
    try:
        return jsonify(tools_extra.standardize(data.get('smiles'), data.get('steps')))
    except tools_extra.ToolError as e:
        return _tool_error(e)


@app.route('/prep/convert', methods=['POST'])
@metered(entitlements.PREDICTION, tool='convert')
def convert_route():
    data = body()
    try:
        return jsonify(tools_extra.convert(data.get('smiles'), data.get('format', 'molblock')))
    except tools_extra.ToolError as e:
        return _tool_error(e)


@app.route('/liabilities', methods=['POST'])
@metered(entitlements.PREDICTION, tool='liabilities')
def liabilities_route():
    """PAINS, Brenk and NIH alerts, plus tractability, in one verdict."""
    try:
        return jsonify(tools_extra.liabilities(body().get('smiles')))
    except tools_extra.ToolError as e:
        return _tool_error(e)


# ── Phase 7 part two: matched pairs, scaffolds, targets, sequences ──────────

@app.route('/matched-pairs', methods=['POST'])
@metered(entitlements.PREDICTION, tool='matched_pairs')
def matched_pairs_route():
    """Single-change analogues of a molecule, with computed property deltas."""
    data = body()
    try:
        return jsonify(tools_chem.matched_pairs(
            data.get('smiles'), _SEARCH_LIBRARY,
            top=data.get('top', 25), max_cuts=data.get('max_cuts', 2)))
    except tools_chem.ToolError as e:
        return _tool_error(e)


@app.route('/scaffolds', methods=['POST'])
@metered(entitlements.PREDICTION, tool='scaffolds')
def scaffolds_route():
    data = body()
    try:
        return jsonify(tools_chem.scaffold_analysis(
            data.get('smiles'), top=data.get('top', 50)))
    except tools_chem.ToolError as e:
        return _tool_error(e)


@app.route('/scaffolds/rgroups', methods=['POST'])
@metered(entitlements.PREDICTION, tool='rgroups')
def rgroups_route():
    data = body()
    try:
        return jsonify(tools_chem.r_groups(data.get('smiles'), data.get('core')))
    except tools_chem.ToolError as e:
        return _tool_error(e)


@app.route('/targets/search', methods=['POST'])
@metered(entitlements.PREDICTION, tool='target_search')
def target_search_route():
    data = body()
    try:
        return jsonify(tools_bio.find_targets(data.get('query'),
                                              limit=data.get('limit', 10)))
    except tools_bio.ToolError as e:
        return _tool_error(e)


@app.route('/targets/activities', methods=['POST'])
@metered(entitlements.PREDICTION, tool='target_activities')
def target_activities_route():
    data = body()
    try:
        return jsonify(tools_bio.target_activities(
            data.get('chembl_id'), limit=data.get('limit', 50)))
    except tools_bio.ToolError as e:
        return _tool_error(e)


@app.route('/targets/drugs', methods=['POST'])
@metered(entitlements.PREDICTION, tool='target_drugs')
def target_drugs_route():
    data = body()
    try:
        return jsonify(tools_bio.approved_drugs(data.get('chembl_id'),
                                                limit=data.get('limit', 25)))
    except tools_bio.ToolError as e:
        return _tool_error(e)


@app.route('/sequence', methods=['POST'])
@metered(entitlements.PREDICTION, tool='sequence_fetch')
def sequence_route():
    data = body()
    try:
        entry = tools_bio.fetch_sequence(data.get('accession'))
        entry['properties'] = tools_bio.sequence_properties(entry['sequence'])
        return jsonify(entry)
    except tools_bio.ToolError as e:
        return _tool_error(e)


@app.route('/sequence/properties', methods=['POST'])
@metered(entitlements.PREDICTION, tool='sequence_properties')
def sequence_properties_route():
    try:
        return jsonify(tools_bio.sequence_properties(body().get('sequence')))
    except tools_bio.ToolError as e:
        return _tool_error(e)


@app.route('/sequence/align', methods=['POST'])
@metered(entitlements.PREDICTION, tool='sequence_align')
def sequence_align_route():
    data = body()
    try:
        return jsonify(tools_bio.align_pair(data.get('a'), data.get('b')))
    except tools_bio.ToolError as e:
        return _tool_error(e)


@app.route('/search/similar', methods=['POST'])
@metered(entitlements.PREDICTION, tool='similarity_search')
def similarity_route():
    data = body()
    try:
        return jsonify(tools_extra.similarity_search(
            data.get('smiles'), _SEARCH_LIBRARY,
            top=data.get('top', 20), threshold=float(data.get('threshold', 0.3))))
    except tools_extra.ToolError as e:
        return _tool_error(e)


@app.route('/search/substructure', methods=['POST'])
@metered(entitlements.PREDICTION, tool='substructure_search')
def substructure_route():
    data = body()
    try:
        return jsonify(tools_extra.substructure_search(
            data.get('smarts'), _SEARCH_LIBRARY, top=data.get('top', 50)))
    except tools_extra.ToolError as e:
        return _tool_error(e)


@app.route('/conformers', methods=['POST'])
@metered(entitlements.PREDICTION, tool='conformers')
def conformers_route():
    """Generate, minimise and cluster conformers. Downloadable as SDF."""
    data = body()
    smiles = str(data.get('smiles') or '').strip()
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return err('Give me a valid SMILES string.')
    try:
        n = max(1, min(int(data.get('n_confs', 10)), 50))
        result = conformer_search(mol, n_confs=n,
                                  forcefield=data.get('forcefield', 'MMFF94'))
        return jsonify(result)
    except ChemError as e:
        return err(str(e), 400)


# ── Public stats and lab inquiries ───────────────────────────────────────────

# Corpus figures come from the build's own manifest rather than being typed in,
# so the About page cannot drift from what was actually built. The file is
# small and committed (.gitignore un-ignores it), unlike corpus/v1/records.
_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'corpus', 'v1', 'manifest.json')

# A count below this is not worth putting on a public page. The brief is
# explicit: leave a number out rather than show a small or zero one. The
# threshold also keeps exact account numbers private while they are low.
STAT_MIN = 25


@app.route('/stats/public', methods=['GET'])
def public_stats():
    """Numbers the About page may show. Anything too small is omitted.

    Keys are absent, not zero, when a figure is not worth showing: the page
    renders whatever it is given, so it cannot display an embarrassing count
    by accident.
    """
    out = {'corpus': {}, 'live': {}}
    try:
        with open(_MANIFEST, encoding='utf-8') as fh:
            m = json.load(fh)
        out['corpus'] = {
            'complexes': m.get('complexes_kept'),
            'proteins': m.get('distinct_proteins'),
            'ligands': m.get('distinct_ligands'),
            'labelled_atoms': m.get('ligand_atoms_total'),
        }
    except Exception:
        pass                       # corpus not present in this image

    try:
        with db.connect() as conn:
            counts = {
                'accounts': conn.one('SELECT COUNT(*) AS n FROM users')['n'],
                'saved_items': conn.one('SELECT COUNT(*) AS n FROM items')['n'],
                'fragments_saved': conn.one('SELECT COUNT(*) AS n FROM fragment_library')['n'],
            }
        out['live'] = {k: v for k, v in counts.items() if v and v >= STAT_MIN}
    except Exception:
        out['live'] = {}           # never fail the page over a stats query
    return jsonify(out)


@app.route('/lab-inquiry', methods=['POST'])
def lab_inquiry():
    """The "for labs" form on /about. A lead, so the row is the record.

    The email is a notification and is allowed to fail: losing the database
    row would lose the lead, losing the email only delays it.
    """
    data = body()
    name = str(data.get('name') or '').strip()
    email = str(data.get('email') or '').strip()
    institution = str(data.get('institution') or '').strip()
    group_size = str(data.get('group_size') or '').strip()
    message = str(data.get('message') or '').strip()

    if not name or not email:
        return err('Name and email are required')
    if '@' not in email or len(email) > 254 or ' ' in email:
        return err('That email address does not look right')
    for field, value, cap in (('name', name, 120), ('institution', institution, 200),
                              ('group_size', group_size, 40), ('message', message, 4000)):
        if len(value) > cap:
            return err('%s is too long (max %d characters)' % (field.capitalize(), cap))

    try:
        with db.connect() as conn:
            conn.execute(
                'INSERT INTO lab_inquiries (name, email, institution, group_size, message, source) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (name[:120], email[:254], institution[:200] or None,
                 group_size[:40] or None, message[:4000] or None,
                 str(data.get('source') or 'about')[:40]))
    except db.DatabaseUnavailable as e:
        return err(f'Database unavailable, please email instead: {e}', 503)

    notify_lab_inquiry(name, email, institution, group_size, message)
    return jsonify({'ok': True})


def _send_email(to, subject, text, reply_to=None):
    """Send one plain-text email, when SMTP is configured. Never raises.

    Returns True only if it was actually handed to a server, so a caller can
    tell the user whether to expect it rather than claiming a send that never
    happened. With no SMTP_HOST set this logs and returns False, which is the
    correct answer on a fresh deploy: every feature that sends mail here also
    works without it, because the row in the database is the record and the
    email is only a notification.

    Configured with SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM.
    """
    host = os.environ.get('SMTP_HOST')
    if not host or not to:
        print('[mail] not sent (no SMTP configured): %r to %s' % (subject, to))
        return False
    try:
        import smtplib
        from email.message import EmailMessage
        msg = EmailMessage()
        msg['Subject'] = subject
        msg['From'] = os.environ.get('SMTP_FROM',
                                     os.environ.get('SMTP_USER', to))
        msg['To'] = to
        if reply_to:
            msg['Reply-To'] = reply_to
        msg.set_content(text)
        with smtplib.SMTP(host, int(os.environ.get('SMTP_PORT', 587)),
                          timeout=15) as s:
            s.starttls()
            smtp_user = os.environ.get('SMTP_USER')
            if smtp_user:
                s.login(smtp_user, os.environ.get('SMTP_PASSWORD', ''))
            s.send_message(msg)
        return True
    except Exception as e:                                    # noqa: BLE001
        print('[mail] failed (%r to %s): %s' % (subject, to, e))
        return False


def notify_lab_inquiry(name, email, institution, group_size, message):
    """Email the inquiry, when SMTP is configured. Never raises.

    Configured with SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD and
    INQUIRY_TO. With none of them set the row is still saved and the inquiry
    is visible at /admin/inquiries, so the form works on a fresh deploy.
    """
    # Defaults to the founder address, so delivery needs only SMTP credentials
    # rather than remembering to set the recipient too.
    to = os.environ.get('INQUIRY_TO') or SITE.FOUNDER_EMAIL
    host = os.environ.get('SMTP_HOST')
    if not host or not to:
        # No SMTP configured: the lead is already saved and is listed at
        # /admin/inquiries, so this is a notice, not a failure.
        print('[inquiry] saved (no SMTP configured) %s <%s> %s'
              % (name, email, institution or ''))
        return
    try:
        import smtplib
        from email.message import EmailMessage
        msg = EmailMessage()
        msg['Subject'] = 'SmileBERTa lab inquiry: %s' % (institution or name)
        msg['From'] = os.environ.get('SMTP_FROM', os.environ.get('SMTP_USER', to))
        msg['To'] = to
        msg['Reply-To'] = email
        msg.set_content(
            'Name: %s\nEmail: %s\nInstitution: %s\nGroup size: %s\n\n%s\n'
            % (name, email, institution or '-', group_size or '-', message or '-'))
        port = int(os.environ.get('SMTP_PORT', 587))
        with smtplib.SMTP(host, port, timeout=15) as s:
            s.starttls()
            user = os.environ.get('SMTP_USER')
            if user:
                s.login(user, os.environ.get('SMTP_PASSWORD', ''))
            s.send_message(msg)
    except Exception as e:
        # The lead is already saved; a failed notification must not 500.
        print('[inquiry] email failed: %s' % e)


@app.route('/admin/inquiries', methods=['GET'])
@login_required
def admin_inquiries(user):
    """Lab inquiries, newest first. Without this the leads are invisible."""
    if not is_admin_name(user['username']):
        return err('Admins only', 403)
    with db.connect() as conn:
        rows = conn.all('SELECT * FROM lab_inquiries ORDER BY id DESC LIMIT 500')
    return jsonify({'inquiries': [{**r, 'created_at': _iso(r['created_at'])} for r in rows]})


@app.route('/admin/inquiries/<int:inquiry_id>', methods=['POST'])
@login_required
def admin_inquiry_update(user, inquiry_id):
    """Mark a lead followed up, and keep a note on it.

    POST, not PATCH, although PATCH is what this does. The CORS policy on
    this app allows GET, POST, PUT, DELETE and OPTIONS, so a PATCH is
    refused at the preflight and never reaches the handler. The site and the
    API are different origins in production, so that is not a local quirk.
    Every other write route here is a POST; this matches them.

    The table has carried `handled` and `notes` since it was created, but
    nothing could write them, so every lead stayed permanently unhandled and
    the brief's "follow up within 24 hours, every time" had nothing to track
    against. A lead is never deleted here: marking it handled is reversible,
    which is the point of a record.
    """
    if not is_admin_name(user['username']):
        return err('Admins only', 403)
    data = body()
    sets, args = [], []
    if 'handled' in data:
        sets.append('handled = ?')
        args.append(1 if data.get('handled') else 0)
    if 'notes' in data:
        sets.append('notes = ?')
        args.append((data.get('notes') or '').strip()[:2000] or None)
    if not sets:
        return err('Nothing to update', 400)
    args.append(inquiry_id)
    with db.connect() as conn:
        conn.execute('UPDATE lab_inquiries SET %s WHERE id = ?' % ', '.join(sets), args)
        row = conn.one('SELECT * FROM lab_inquiries WHERE id = ?', (inquiry_id,))
    if not row:
        return err('No such inquiry', 404)
    return jsonify({'inquiry': {**row, 'created_at': _iso(row['created_at'])}})


@app.route('/account/onboarding', methods=['GET'])
@login_required
def account_onboarding(user):
    """The first-run checklist (Phase 10.2), measured rather than remembered.

    Each step is answered from what the account has actually done, so it
    cannot drift: there is no flag to set, nothing to get out of step with
    reality, and anybody who did a step before this shipped already has it
    ticked. The panel removes itself once all three are done.
    """
    uid = user['id']
    with db.connect() as conn:
        ran = conn.one('SELECT COUNT(*) AS n FROM usage_events WHERE user_id = ?',
                       (uid,))['n']
        saved = conn.one('SELECT COUNT(*) AS n FROM items WHERE user_id = ?',
                         (uid,))['n']
        asked = conn.one('SELECT COUNT(*) AS n FROM usage_events WHERE user_id = ? '
                         "AND resource LIKE 'bert%'", (uid,))['n']
    steps = [
        {'key': 'run', 'done': bool(ran),
         'title': 'Run a tool',
         'detail': 'Dock benzamidine into trypsin. The receptor and the box fill '
                   'themselves in, so it is one button and about ten seconds.',
         'href': 'docking', 'cta': 'Open Docking'},
        {'key': 'save', 'done': bool(saved),
         'title': 'Keep the result',
         'detail': 'Press Save on a result and it lands here, re-openable and '
                   're-runnable. Anything Bert docks is saved for you.',
         'href': 'tools', 'cta': 'Browse the tools'},
        {'key': 'bert', 'done': bool(asked),
         'title': 'Ask Bert to do it for you',
         'detail': 'Bert drives the same tools from a plain sentence and reports '
                   'what it ran and what it found.',
         'href': 'bert', 'cta': 'Ask Bert'},
    ]
    done = sum(1 for s in steps if s['done'])
    return jsonify({'steps': steps, 'done': done, 'total': len(steps),
                    'complete': done == len(steps)})


# ── Outreach: activation and nudge emails (Phase 10.2, Phase 9.3) ────────────
# Selection and sending live in outreach.py. These routes are what runs them,
# and the unsubscribe, which must work without an account.

@app.route('/admin/outreach', methods=['GET'])
@login_required
def admin_outreach_preview(user):
    """Who would be written to, without sending anything."""
    if not is_admin_name(user['username']):
        return err('Admins only', 403)
    with db.connect() as conn:
        preview = outreach.run(conn, None, SITE.SITE_URL, dry_run=True)
    return jsonify({
        **preview,
        'smtp_configured': bool(os.environ.get('SMTP_HOST')),
        'note': ('Nothing is scheduled on this deployment. These emails are sent '
                 'only when something calls POST /admin/outreach, so until a cron '
                 'or a scheduled job does, none go out.'),
    })


@app.route('/admin/outreach', methods=['POST'])
@login_required
def admin_outreach_send(user):
    """Send what is due. One email per person per reason, ever."""
    if not is_admin_name(user['username']):
        return err('Admins only', 403)
    if not os.environ.get('SMTP_HOST'):
        return err('No SMTP is configured, so nothing can be sent. Set SMTP_HOST '
                   'and the rest of the SMTP_* variables first.', 400)
    with db.connect() as conn:
        result = outreach.run(
            conn,
            lambda to, subject, text: _send_email(to, subject, text),
            SITE.SITE_URL)
    return jsonify(result)


@app.route('/unsubscribe', methods=['GET', 'POST'])
def unsubscribe_route():
    """Turn off outreach for whoever holds this token.

    No account needed and nothing is revealed about an address that does not
    match: an unknown token gets the same answer as a known one, so this
    cannot be used to test whether somebody has signed up.
    """
    token = (request.args.get('t') or (body() or {}).get('t') or '').strip()
    with db.connect() as conn:
        outreach.unsubscribe(conn, token)
    return jsonify({'ok': True,
                    'message': 'You will not receive any more email from '
                               'SmileBERTa. Your account and your work are '
                               'untouched.'})


# ── API keys (Phase 4.2 api_calls_per_month, Phase 10.3) ─────────────────────
# A key authenticates as its owner on the routes that already exist. See
# apikeys.py for why there is no parallel /v1/ surface beside them.

@app.route('/account/api-keys', methods=['GET'])
@login_required
def api_keys_list(user):
    ent = entitlements.get_entitlements(user=user)
    allowance = (ent['limits'] or {}).get('api_calls_per_month') or 0
    with db.connect() as conn:
        keys = apikeys.listing(conn, user['id'])
    state = entitlements.state(entitlements.API_CALLS, meter_ident(user), user=user)
    return jsonify({
        'keys': [{**k, 'created_at': _iso(k['created_at']),
                  'last_used_at': _iso(k['last_used_at']),
                  'revoked_at': _iso(k['revoked_at'])} for k in keys],
        'allowance': allowance,
        'used': state.get('used'),
        'plan': ent['plan'],
        'max_keys': apikeys.MAX_KEYS_PER_USER,
        # Said up front rather than letting someone mint a key and discover
        # this on their first request. A free account may hold a key; it has
        # no allowance to spend with it.
        'usable': allowance > 0,
        'message': (None if allowance > 0 else
                    'Your plan includes no API calls, so a key will be refused '
                    'on the first request. The Researcher and Lab plans '
                    'include an allowance.'),
    })


@app.route('/account/api-keys', methods=['POST'])
@login_required
def api_keys_create(user):
    try:
        with db.connect() as conn:
            made = apikeys.create(conn, user['id'], body().get('name'))
    except apikeys.KeyError_ as e:
        return err(str(e), 400)
    # The only moment the plain key exists anywhere. It is not stored, cannot
    # be recovered, and is never written to the log.
    return jsonify({'created': made,
                    'warning': 'This is the only time this key will be shown. '
                               'Copy it now: it cannot be recovered.'})


@app.route('/account/api-keys/<int:key_id>/revoke', methods=['POST'])
@login_required
def api_keys_revoke(user, key_id):
    try:
        with db.connect() as conn:
            apikeys.revoke(conn, user['id'], key_id)
            return jsonify({'keys': [
                {**k, 'created_at': _iso(k['created_at']),
                 'last_used_at': _iso(k['last_used_at']),
                 'revoked_at': _iso(k['revoked_at'])}
                for k in apikeys.listing(conn, user['id'])]})
    except apikeys.KeyError_ as e:
        return err(str(e), 400)


# ── Organisations and seats (Phase 4.2, Phase 9.6) ───────────────────────────
# The Lab tier has advertised ten seats since the pricing page shipped and
# nothing could create an organisation, so `seats` sat in pricing.UNBUILT and
# the table rendered it struck through. These routes are what let it come out.

@app.route('/org', methods=['GET'])
@login_required
def org_state(user):
    with db.connect() as conn:
        return jsonify(orgs.state(conn, user['id'], _plan_of(user)))


@app.route('/org', methods=['POST'])
@login_required
def org_create(user):
    try:
        with db.connect() as conn:
            org_id = orgs.create_org(conn, user['id'], body().get('name'),
                                     _plan_of(user))
            return jsonify(orgs.state(conn, user['id'], _plan_of(user))
                           | {'created': org_id})
    except orgs.OrgError as e:
        return err(str(e), 400)


@app.route('/org/invites', methods=['POST'])
@login_required
def org_invite(user):
    """Offer a seat. The response carries the link the owner shares.

    The link is returned rather than only emailed. An email can be lost in a
    spam folder and there is no guarantee SMTP is configured at all, so the
    owner always has the code in front of them. If a mailer is configured the
    invite is also sent, and a send failure does not fail the invite: the
    seat is offered either way and the row is the record.
    """
    with db.connect() as conn:
        org = orgs.org_for_user(conn, user['id'])
        if not org:
            return err('You are not in an organisation yet.', 400)
        try:
            inv = orgs.invite(conn, org['id'], user['id'], body().get('email'))
        except orgs.OrgError as e:
            return err(str(e), 400)
        state = orgs.state(conn, user['id'], _plan_of(user))

    link = '%s/login?invite=%s' % (SITE.SITE_URL.rstrip('/'), inv['code'])
    emailed = False
    if inv.get('email'):
        emailed = _send_email(
            inv['email'],
            'You have been invited to %s on SmileBERTa' % org['name'],
            'You have been given a seat on %s\'s SmileBERTa Lab plan.\n\n'
            'Open this link to join:\n%s\n\n'
            'If you do not have an account yet, create one first and then open '
            'the link again.\n' % (org['name'], link))
    return jsonify({'invite': {'id': inv['id'], 'email': inv['email'],
                               'code': inv['code'], 'link': link},
                    'emailed': emailed, **state})


@app.route('/org/invites/<int:invite_id>/revoke', methods=['POST'])
@login_required
def org_invite_revoke(user, invite_id):
    with db.connect() as conn:
        org = orgs.org_for_user(conn, user['id'])
        if not org:
            return err('You are not in an organisation.', 400)
        try:
            orgs.revoke_invite(conn, org['id'], user['id'], invite_id)
        except orgs.OrgError as e:
            return err(str(e), 400)
        return jsonify(orgs.state(conn, user['id'], _plan_of(user)))


@app.route('/org/invites/accept', methods=['POST'])
@login_required
def org_invite_accept(user):
    try:
        with db.connect() as conn:
            joined = orgs.accept(conn, user['id'], body().get('code'))
    except orgs.OrgError as e:
        return err(str(e), 400)
    with db.connect() as conn:
        return jsonify({'joined': joined,
                        **orgs.state(conn, user['id'], _plan_of(user))})


@app.route('/org/members/<int:member_id>/remove', methods=['POST'])
@login_required
def org_member_remove(user, member_id):
    with db.connect() as conn:
        org = orgs.org_for_user(conn, user['id'])
        if not org:
            return err('You are not in an organisation.', 400)
        try:
            orgs.remove_member(conn, org['id'], user['id'], member_id)
        except orgs.OrgError as e:
            return err(str(e), 400)
    with db.connect() as conn:
        return jsonify(orgs.state(conn, user['id'], _plan_of(user)))


@app.route('/org/progress', methods=['GET'])
@login_required
def org_progress(user):
    """The instructor view: who has finished what."""
    with db.connect() as conn:
        org = orgs.org_for_user(conn, user['id'])
        if not org:
            return err('You are not in an organisation.', 400)
        try:
            return jsonify(orgs.progress_report(conn, org['id'], user['id'], academy))
        except orgs.OrgError as e:
            return err(str(e), 403)


# ── Billing (Phase 5) ────────────────────────────────────────────────────────

@app.route('/billing/config', methods=['GET'])
def billing_config():
    """What the pricing page may offer. Dark until Stripe is configured."""
    st = billing.available()
    return jsonify({
        'available': st['available'],
        'message': st.get('message'),
        'test_mode': st.get('test_mode', False),
        'buyable': billing.buyable_plans(),
        'tiers': pricing.TIERS,
        'packs': pricing.OVERAGE_PACKS,
    })


@app.route('/billing/checkout', methods=['POST'])
@login_required
def billing_checkout(user):
    data = body()
    plan = str(data.get('plan') or '').strip()
    cadence = str(data.get('cadence') or 'monthly').strip()
    if plan not in pricing.TIERS or pricing.TIERS[plan]['price_monthly'] <= 0:
        return err('Unknown plan')
    try:
        return jsonify({'url': billing.checkout_url(user, plan, cadence)})
    except billing.BillingError as e:
        return err(str(e), 503)
    except Exception as e:
        app.logger.exception('checkout failed')
        return err('Could not start checkout: %s' % e, 502)


@app.route('/billing/pack', methods=['POST'])
@login_required
def billing_pack(user):
    pack_id = str(body().get('pack') or '').strip()
    try:
        return jsonify({'url': billing.pack_checkout_url(user, pack_id)})
    except billing.BillingError as e:
        return err(str(e), 503)
    except Exception as e:
        app.logger.exception('pack checkout failed')
        return err('Could not start checkout: %s' % e, 502)


@app.route('/billing/portal', methods=['POST'])
@login_required
def billing_portal(user):
    """Stripe's Customer Portal. Cancel, upgrade, card, invoices."""
    try:
        return jsonify({'url': billing.portal_url(user)})
    except billing.BillingError as e:
        return err(str(e), 503)
    except Exception as e:
        app.logger.exception('portal failed')
        return err('Could not open the billing portal: %s' % e, 502)


@app.route('/billing/webhook', methods=['POST'])
def billing_webhook():
    """The source of truth for what somebody has paid for.

    Not the redirect back from Checkout: a user who closes the tab after
    paying must still get what they paid for, and a user who edits the
    success URL must not.
    """
    signature = request.headers.get('Stripe-Signature', '')
    try:
        event = billing.verify(request.get_data(), signature)
    except billing.BillingError as e:
        app.logger.warning('rejected webhook: %s', e)
        return err('Invalid signature', 400)
    try:
        return jsonify(billing.handle(event))
    except Exception as e:
        # A 500 tells Stripe to retry, which is what we want, and the handler
        # is idempotent so a retry is safe.
        app.logger.exception('webhook handler failed')
        return err('Handler failed: %s' % e, 500)


@app.route('/admin/costs', methods=['GET'])
@login_required
def admin_costs(user):
    """What a Bert message actually costs (Phase 3.4).

    You cannot price what you cannot see. Every limit in Phase 4 is derived
    from the average here, so it reports the measured number and says plainly
    when there is not enough traffic to trust it.
    """
    if not is_admin_name(user['username']):
        return err('Admins only', 403)
    try:
        summary = db.bert_cost_summary(days=int(request.args.get('days', 30)))
    except db.DatabaseUnavailable as e:
        return err(f'Database unavailable: {e}', 503)

    overall = dict(summary['overall'] or {})
    messages = overall.get('messages') or 0
    total_cost = overall.get('cost') or 0.0
    avg = (total_cost / messages) if messages else None

    cache_read = overall.get('cache_read') or 0
    billed_in = overall.get('in_tokens') or 0
    # What share of input tokens were served from cache. The point of 3.2.
    cache_hit_rate = (cache_read / (cache_read + billed_in)) if (cache_read + billed_in) else 0.0

    return jsonify({
        'messages': messages,
        'total_cost_usd': round(total_cost, 4),
        'avg_cost_per_message': round(avg, 4) if avg is not None else None,
        'target_cost_per_message': pricing.TARGET_COST_PER_BERT_MESSAGE,
        'configured_cost_per_message': pricing.OBSERVED_COST_PER_BERT_MESSAGE,
        'enough_data': messages >= 25,
        'cache_hit_rate': round(cache_hit_rate, 3),
        'tokens': {'input': billed_in, 'output': overall.get('out_tokens') or 0,
                   'cache_read': cache_read, 'cache_write': overall.get('cache_write') or 0},
        'tool_calls': overall.get('tool_calls') or 0,
        'by_day': [dict(r) for r in summary['by_day']],
        'by_model': [dict(r) for r in summary['by_model']],
        'by_user': [dict(r) for r in summary['by_user']],
        'recent': [{**dict(r), 'created_at': _iso(r['created_at'])} for r in summary['recent']],
        'prices': pricing.MODEL_PRICES,
        'routing': {'simple': pricing.MODEL_SIMPLE, 'standard': pricing.MODEL_STANDARD,
                    'complex': pricing.MODEL_COMPLEX},
        'tier_violations': pricing.tier_violations(avg),
    })


@app.route('/admin/feedback', methods=['GET'])
@login_required
def admin_feedback(user):
    """Counts plus the raw rows, for building a training set later."""
    if not is_admin_name(user['username']):
        return err('Admins only', 403)
    limit = max(1, min(int(request.args.get('limit', 500)), 5000))
    with db.connect() as conn:
        counts = conn.all('SELECT tool, verdict, COUNT(*) AS n FROM feedback GROUP BY tool, verdict')
        rows = conn.all('SELECT * FROM feedback ORDER BY id DESC LIMIT ?', (limit,))
    for r in rows:
        r['created_at'] = _iso(r.get('created_at'))
    return jsonify({'counts': counts, 'rows': rows, 'total': sum(c['n'] for c in counts)})


# ── ADMET ────────────────────────────────────────────────────────────────────

def _free_transformers():
    """Release the cached RoBERTa models before a memory-heavy request.

    The same thing docking does before preparing a receptor. This service has
    512 MB; warm-up leaves a transformer resident, and the pharmacophore
    routes then add torch, a checkpoint and a parsed structure on top. The
    first production call to /pharmacophore returned 502 and took the whole
    process with it.

    Cheap to get wrong in the other direction too, so it is only called on the
    pharmacophore routes, not globally: evicting the classifier on every
    request would make /classify_smiles reload a 250 MB model each time.
    """
    try:
        models.unload_all()
    except Exception:
        pass


# ── Pocket cache ─────────────────────────────────────────────────────────────
# Demo traffic hits the same handful of entries over and over -- 3PTB, 4EY7,
# 1HSG are the examples on the page -- and each request otherwise re-fetches
# the structure from RCSB, re-parses it and re-derives the pocket, about 1.2s
# of the 1.5s a prediction takes.
#
# Only the derived records are cached, never the raw PDB text: the text is
# hundreds of kilobytes per entry and this service has 512 MB, while a pocket
# record is a few kilobytes. Small and bounded, so a burst of visitors cannot
# grow it without limit.
_POCKET_CACHE = OrderedDict()
_POCKET_CACHE_MAX = 12
_pocket_lock = threading.Lock()


def _pocket_entries(pdb_id):
    """Usable complexes for one PDB entry, cached by identifier.

    Returns a list of small dicts rather than the records complexes.select
    produces, because those carry the full structure text and an RDKit
    molecule. The pose and the pocket are what the models need.
    """
    with _pocket_lock:
        hit = _POCKET_CACHE.get(pdb_id)
        if hit is not None:
            _POCKET_CACHE.move_to_end(pdb_id)
            return hit

    from pharmacophore import complexes as C
    from pharmacophore import serve as ph_serve

    found = [r for r in C.select(pdb_id, uniprot=False) if not r.get('rejected')]
    entries = []
    for rec in found:
        try:
            pocket = ph_serve.pocket_from_pdb(rec['pdb_text'], rec['ligand_mol'])
        except Exception:
            continue
        entries.append({
            'comp_id': rec['comp_id'],
            'smiles': rec['smiles'],
            'inchikey': rec.get('inchikey'),
            'pocket_record': pocket,
            # Flattened here so the reverse route does not need the structure.
            'pocket_residues': ['%s %s%s' % (k[0], k[1], k[2])
                                for k in (rec.get('pocket') or {})],
        })

    with _pocket_lock:
        _POCKET_CACHE[pdb_id] = entries
        _POCKET_CACHE.move_to_end(pdb_id)
        while len(_POCKET_CACHE) > _POCKET_CACHE_MAX:
            _POCKET_CACHE.popitem(last=False)
    return entries


@app.route('/pharmacophore/status')
def pharmacophore_status():
    """Whether the model is available, and what it actually measured.

    The metrics come with the model rather than from this file, so a redeploy
    with a different checkpoint cannot leave a stale claim on the page.
    """
    try:
        from pharmacophore import serve as ph_serve
    except Exception as e:
        return jsonify({'available': False, 'reason': f'not installed: {e}'})
    if not ph_serve.available():
        # Distinguish "nothing configured" from "configured but the fetch
        # failed". The two need completely different fixes and used to produce
        # identical messages.
        return jsonify({'available': False,
                        'reason': (getattr(ph_serve, 'last_error', None)
                                   or 'no trained checkpoint on this host')})
    try:
        _net, blob = ph_serve._model()
        meta = blob.get('metadata') or {}
        return jsonify({
            'available': True,
            'kind': blob.get('kind'),
            'interactions': blob.get('interactions'),
            'trained_on_complexes': meta.get('complexes'),
            'test_macro_auc': meta.get('test_macro_auc'),
            'ablation_delta': meta.get('ablation_delta'),
            'ablation_verdict': meta.get('ablation_verdict'),
            # Shown so the page cannot present pose-free output as
            # protein-specific; see /learn-pharmacophore.
            'needs_pose_for_protein_specific': True,
        })
    except Exception as e:
        return jsonify({'available': False, 'reason': str(e)[:160]})


@app.route('/pharmacophore/reverse/status')
def pharmacophore_reverse_status():
    """Whether the pocket-to-fragment model is loaded on this host.

    The page used to answer this by posting an empty request to
    /pharmacophore/fragments and reading the wording of the error it got
    back. That route is metered, so simply opening the page spent one of the
    visitor's prediction-tool calls for the day before they had asked for
    anything, and the check depended on an error string staying phrased the
    way a regular expression in the page expected. A free status route costs
    nothing and says so plainly.
    """
    try:
        from pharmacophore import reverse_serve as RS
    except Exception as e:
        return jsonify({'available': False,
                        'reason': 'reverse model not installed: %s' % str(e)[:140]})
    try:
        if not RS.available():
            return jsonify({'available': False,
                            'reason': (getattr(RS, 'last_error', None)
                                       or 'No trained reverse model on this host')})
    except Exception as e:
        return jsonify({'available': False, 'reason': str(e)[:160]})
    return jsonify({'available': True})


@app.route('/pharmacophore', methods=['POST'])
@metered(entitlements.PREDICTION, tool='pharmacophore')
def pharmacophore_route():
    """Per-atom pharmacophore prediction for one molecule.

    With `pdb_id`, the co-crystallised pose in that entry is used and the
    answer is specific to that site. Without it the pocket is masked and the
    answer is ligand-only — a weaker and different claim, which the payload
    states rather than leaving to the caller.
    """
    try:
        from pharmacophore import serve as ph_serve
    except Exception as e:
        return err(f'pharmacophore model not installed: {e}', 503)
    if not ph_serve.available():
        return err('No trained pharmacophore model on this host', 503)

    data = body()
    smiles = (data.get('smiles') or '').strip()
    if not smiles:
        return err('smiles is required')
    if len(smiles) > 600:
        return err('SMILES too long')

    pocket_record = None
    stereo_note = None
    pdb_id = (data.get('pdb_id') or '').strip().upper()
    if pdb_id:
        if not (len(pdb_id) == 4 and pdb_id.isalnum()):
            return err('pdb_id must be a 4-character PDB code')
        try:
            # Cached by identifier: the derived pocket, not the structure
            # text. Repeat requests for the same entry -- which is most demo
            # traffic -- skip the RCSB fetch and the parse.
            found = _pocket_entries(pdb_id)
            if not found:
                return err(f'No usable ligand found in {pdb_id}', 404)
            # Match the requested molecule to a ligand in the entry; without a
            # match the stored pose belongs to a different molecule and the
            # neighbourhoods would describe the wrong atoms.
            target = Chem.MolFromSmiles(smiles)
            key = Chem.MolToInchiKey(target) if target else None
            chosen = next((r for r in found if r.get('inchikey') == key), None)

            stereo_note = None
            if chosen is None and key:
                # Fall back to the connectivity layer -- the first block of an
                # InChIKey, which ignores stereochemistry. Donepezil in 4EY7 is
                # the (S) enantiomer; anyone typing the molecule from memory
                # writes it without the stereocentre and got "does not contain
                # that molecule" for what is plainly the right ligand.
                #
                # Safe because the crystal ligand's own SMILES is what gets
                # predicted (below), not the string the caller sent: the pose,
                # the atom order and the answer all come from the structure.
                # The response says the substitution happened rather than
                # quietly returning a different molecule's stereochemistry.
                skeleton = key.split('-')[0]
                chosen = next((r for r in found
                               if (r.get('inchikey') or '').split('-')[0] == skeleton),
                              None)
                if chosen is not None:
                    stereo_note = (
                        'matched %s by connectivity; the crystal ligand has '
                        'defined stereochemistry (%s) and that is what was '
                        'predicted' % (chosen['comp_id'], chosen['smiles']))

            if chosen is None:
                names = ', '.join(sorted({r['comp_id'] for r in found})[:8])
                return err(f'{pdb_id} does not contain that molecule. '
                           f'Ligands present: {names}', 404)
            pocket_record = chosen['pocket_record']
            smiles = chosen['smiles']
        except Exception as e:
            return err(f'Could not build a pocket from {pdb_id}: {e}', 502)

    # Free the RoBERTa models first, exactly as docking does. The API runs on
    # a 512 MB tier with a transformer already resident from warm-up; adding
    # torch, a second checkpoint and a parsed structure on top of that killed
    # the service with a 502 the first time this route was called in
    # production. The classifier reloads on its next request.
    _free_transformers()

    try:
        out = ph_serve.predict(smiles, pocket_record=pocket_record,
                               threshold=float(data.get('threshold', 0.5)))
    except ValueError as e:
        return err(str(e))
    except Exception as e:
        return err(f'Prediction failed: {e}', 500)

    if stereo_note:
        out['stereo_note'] = stereo_note
    if pocket_record and pdb_id:
        # Echoed so the page can show the structure the prediction was made
        # against. The viewer fetches it from RCSB itself; this is only the
        # identifier, not the file.
        out['pdb_id'] = pdb_id
        out['comp_id'] = chosen['comp_id']

    if data.get('svg', True):
        try:
            # The predicted atoms are highlighted on the drawing, not just
            # listed by index. A list of indices is not a pharmacophore anyone
            # can read; the point of the tool is to see which part of the
            # molecule binds. Highlighting uses the model's own threshold, so
            # the picture and the table cannot disagree.
            drawn = Chem.MolFromSmiles(out['smiles'])
            highlight = [i for i in out['pharmacophore_atoms']
                         if i < drawn.GetNumAtoms()]
            out['svg'] = depict_svg(drawn, highlight=highlight,
                                    dark=bool(data.get('dark')))
        except Exception:
            out['svg'] = None
    return jsonify(out)


@app.route('/pharmacophore/accuracy')
def pharmacophore_accuracy_route():
    """Per-molecule accuracy, scored one ligand at a time.

    Separate from `/status` because it answers a different question. The macro
    AUC there pools every atom of every test molecule into one array, which
    rewards getting the easy atoms of easy molecules right. This reports, for
    each held-out ligand, whether the right atoms came back — which is what
    somebody typing in a drug actually wants to know.
    """
    path = os.path.join('corpus', 'v1', 'results', 'pharmacophore_accuracy.json')
    if not os.path.exists(path):
        return jsonify({'available': False,
                        'reason': 'not measured on this host'})
    try:
        with open(path) as handle:
            measured = json.load(handle) or {}
    except Exception as e:
        return jsonify({'available': False, 'reason': str(e)[:160]})
    return jsonify({
        'available': True,
        'regimes': measured,
        # Sent with the numbers, not left to the page, because an accuracy
        # figure for this task is meaningless without it: about 30% of ligand
        # atoms interact, so predicting "none" everywhere scores ~70%.
        'caveat': ('predict_nothing_accuracy is the score a model gets by '
                   'predicting no interaction for every atom; read '
                   'mean_per_atom_accuracy against it, not against zero. '
                   'mean_topk_rate floors at the base rate (~0.3), not at 0.'),
    })


@app.route('/pharmacophore/fragments', methods=['POST'])
@metered(entitlements.PREDICTION, tool='pharmacophore_fragments')
def pharmacophore_fragments_route():
    """The reverse direction: a binding pocket in, ranked fragments out.

    Takes `pdb_id`, derives the pocket from that entry's co-crystallised
    ligand, and ranks a fixed BRICS fragment vocabulary for it. This retrieves
    known chemistry for a site; it does not generate molecules, and the payload
    says so rather than leaving a caller to assume otherwise.
    """
    try:
        from pharmacophore import reverse_serve as RS
    except Exception as e:
        return err(f'reverse model not installed: {e}', 503)
    if not RS.available():
        return err('No trained reverse model on this host', 503)

    data = body()
    residues = data.get('pocket_residues')
    pdb_id = (data.get('pdb_id') or '').strip().upper()
    context = {}

    if not residues:
        if not pdb_id:
            return err('pdb_id or pocket_residues is required')
        if not (len(pdb_id) == 4 and pdb_id.isalnum()):
            return err('pdb_id must be a 4-character PDB code')
        try:
            # Cached by identifier: the derived pocket, not the structure
            # text. Repeat requests for the same entry -- which is most demo
            # traffic -- skip the RCSB fetch and the parse.
            found = _pocket_entries(pdb_id)
            if not found:
                return err(f'No usable ligand found in {pdb_id}', 404)
            chosen = found[0]
            comp = (data.get('comp_id') or '').strip().upper()
            if comp:
                chosen = next((r for r in found if r['comp_id'] == comp), None)
                if chosen is None:
                    names = ', '.join(sorted({r['comp_id'] for r in found})[:8])
                    return err(f'{pdb_id} has no ligand {comp}. '
                               f'Present: {names}', 404)
            # A live record from complexes.select carries `pocket` as a dict
            # keyed by (resname, chain, resi); the corpus stores the flattened
            # strings under `pocket_residues`. The model was fitted on the
            # corpus form, so the live form is converted with build.py's own
            # expression rather than a second format invented here — the
            # descriptor counts residue names and a different spelling would
            # silently produce an all-zero profile.
            residues = list(chosen.get('pocket_residues') or [])
            # Named explicitly: the pocket came from a bound ligand, so this is
            # not an apo-structure result even though the model needs no pose.
            context = {'pdb_id': pdb_id, 'comp_id': chosen['comp_id'],
                       'pocket_defined_by': chosen['comp_id']}
        except Exception as e:
            return err(f'Could not read a pocket from {pdb_id}: {e}', 502)
    else:
        if not isinstance(residues, list) or len(residues) > 400:
            return err('pocket_residues must be a list of at most 400 entries')
        residues = [str(r)[:32] for r in residues]
        context = {'pocket_defined_by': 'supplied by caller'}

    if not residues:
        return err('that entry has no pocket residues to describe', 422)

    _free_transformers()

    try:
        out = RS.predict(residues, top=int(data.get('top', 15)))
    except ValueError as e:
        return err(str(e))
    except Exception as e:
        return err(f'Retrieval failed: {e}', 500)
    out.update(context)

    if data.get('svg', True):
        for entry in out['fragments'][:int(data.get('depict', 6))]:
            try:
                entry['svg'] = depict_svg(Chem.MolFromSmiles(entry['smiles']),
                                          width=150, height=120,
                                          dark=bool(data.get('dark')))
            except Exception:
                entry['svg'] = None
    return jsonify(out)


@app.route('/admet', methods=['POST'])
@metered(entitlements.PREDICTION, tool='admet')
def admet_route():
    """Full ADMET profile for one molecule."""
    try:
        mol = _smiles_mol()
    except ChemError as e:
        return err(str(e))
    try:
        profile = admet.profile(mol)
    except admet.AdmetError as e:
        return err(str(e))
    except Exception as e:
        return err(f'Could not profile that molecule: {e}', 500)
    out = {'profile': profile}
    if body().get('svg', True):
        try:
            out['svg'] = depict_svg(mol)
        except Exception:
            out['svg'] = None
    return jsonify(out)


@app.route('/admet/batch', methods=['POST'])
@metered(entitlements.PREDICTION, tool='admet_batch')
def admet_batch():
    """One compact row per molecule, for screening a list."""
    data = body()
    smiles_list = data.get('smiles_list') or []
    if not smiles_list:
        return err('No SMILES provided')
    if len(smiles_list) > ADMET_BATCH_MAX:
        return err(f'Maximum {ADMET_BATCH_MAX} SMILES per batch')
    results = []
    for raw in smiles_list:
        s = str(raw).strip()
        if not s:
            continue
        try:
            mol = mol_from_smiles(s)
            row = admet.summarise(mol)
            row['input_smiles'] = s
            row['error'] = None
        except (ChemError, admet.AdmetError) as e:
            row = {'input_smiles': s, 'error': str(e)}
        except Exception as e:
            row = {'input_smiles': s, 'error': f'Could not profile: {e}'}
        results.append(row)
    return jsonify({'results': results, 'count': len(results)})


@app.route('/admet/references', methods=['GET'])
def admet_references():
    return jsonify({'references': admet.REFERENCES, 'unavailable': admet.UNAVAILABLE})


# ── Public-data tools (tools_data.py) ─────────────────────────────────────
# All six hit a free public API. They are metered like everything else, both
# because a request still costs this service a worker and because hammering
# someone else's free endpoint from one IP is how a platform gets blocked.

@app.route('/compounds', methods=['POST'])
@metered(entitlements.PREDICTION, tool='compound_lookup')
def compound_lookup_route():
    try:
        return jsonify(tools_data.compound_lookup(body().get('query')))
    except tools_data.ToolError as e:
        return _tool_error(e)


@app.route('/literature', methods=['POST'])
@metered(entitlements.PREDICTION, tool='literature')
def literature_route():
    data = body()
    try:
        return jsonify(tools_data.literature(
            data.get('query'), limit=data.get('limit', 10),
            open_access_only=bool(data.get('open_access_only'))))
    except tools_data.ToolError as e:
        return _tool_error(e)


@app.route('/trials', methods=['POST'])
@metered(entitlements.PREDICTION, tool='trials')
def trials_route():
    data = body()
    try:
        return jsonify(tools_data.clinical_trials(
            data.get('query'), limit=data.get('limit', 10),
            status=data.get('status')))
    except tools_data.ToolError as e:
        return _tool_error(e)


@app.route('/disease-targets', methods=['POST'])
@metered(entitlements.PREDICTION, tool='disease_targets')
def disease_targets_route():
    data = body()
    try:
        return jsonify(tools_data.disease_associations(
            data.get('target'), limit=data.get('limit', 15)))
    except tools_data.ToolError as e:
        return _tool_error(e)


@app.route('/domains', methods=['POST'])
@metered(entitlements.PREDICTION, tool='domains')
def domains_route():
    try:
        return jsonify(tools_data.protein_domains(body().get('accession')))
    except tools_data.ToolError as e:
        return _tool_error(e)


@app.route('/structures', methods=['POST'])
@metered(entitlements.PREDICTION, tool='structures')
def structures_route():
    data = body()
    try:
        return jsonify(tools_data.structures_for_target(
            data.get('accession'), limit=data.get('limit', 15)))
    except tools_data.ToolError as e:
        return _tool_error(e)


# ── Design tools (tools_design.py) ────────────────────────────────────────

@app.route('/tautomers', methods=['POST'])
@metered(entitlements.PREDICTION, tool='tautomers')
def tautomers_route():
    try:
        return jsonify(tools_design.tautomers(body().get('smiles')))
    except tools_design.ToolError as e:
        return _tool_error(e)


@app.route('/reactions', methods=['GET'])
def reactions_catalogue():
    """The reaction list, so the page can offer a choice without guessing."""
    return jsonify({'reactions': tools_design.named_reactions()})


@app.route('/reactions', methods=['POST'])
@metered(entitlements.PREDICTION, tool='reactions')
def reactions_route():
    data = body()
    try:
        return jsonify(tools_design.run_reaction(
            data.get('reaction'), data.get('reactants'),
            smarts=data.get('smarts')))
    except tools_design.ToolError as e:
        return _tool_error(e)


@app.route('/synthesis', methods=['POST'])
@metered(entitlements.PREDICTION, tool='synthesis')
def synthesis_route():
    try:
        return jsonify(tools_design.synthesis_score(body().get('smiles')))
    except tools_design.ToolError as e:
        return _tool_error(e)


@app.route('/overlay', methods=['POST'])
@metered(entitlements.PREDICTION, tool='overlay')
def overlay_route():
    data = body()
    try:
        return jsonify(tools_design.align_molecules(
            data.get('reference'), data.get('probe')))
    except tools_design.ToolError as e:
        return _tool_error(e)


@app.route('/isosteres', methods=['POST'])
@metered(entitlements.PREDICTION, tool='isosteres')
def isosteres_route():
    try:
        return jsonify(tools_design.bioisosteres(body().get('smiles')))
    except tools_design.ToolError as e:
        return _tool_error(e)


# ── Pocket detection (tools_pocket.py) ────────────────────────────────────

@app.route('/pockets/status', methods=['GET'])
def pockets_status():
    """Whether fpocket is in this image.

    The page asks before offering the tool, so a build without the binary
    says so up front rather than failing on submit.
    """
    return jsonify(tools_pocket.status())


@app.route('/pockets', methods=['POST'])
@metered(entitlements.PREDICTION, tool='pockets')
def pockets_route():
    data = body()
    try:
        return jsonify(tools_pocket.find_pockets(
            data.get('pdb'), top=data.get('top', 6)))
    except tools_pocket.ToolError as e:
        return _tool_error(e)


# ── Interaction fingerprints (tools_chem.py) ──────────────────────────────
# The functions have existed since Phase 7 and were never given a route, so
# the capability shipped and no one could reach it.

@app.route('/interactions', methods=['POST'])
@metered(entitlements.PREDICTION, tool='interactions')
def interactions_route():
    data = body()
    try:
        # A second contact list turns this into a comparison. It is the same
        # route because the two have to agree on a residue order to mean
        # anything, and only the server can build that order from both lists.
        second = data.get('compare_to') or data.get('second')
        if second:
            return jsonify(tools_chem.compare_poses(
                data.get('contacts') or [], second))
        # `residues` fixes the bit order so two fingerprints are comparable
        # position by position. Omitted, it is derived from the contacts,
        # which is only safe when comparing a pose with itself.
        return jsonify(tools_chem.interaction_fingerprint(
            data.get('contacts') or [], data.get('residues') or None))
    except tools_chem.ToolError as e:
        return _tool_error(e)


@app.route('/interactions/compare', methods=['POST'])
@metered(entitlements.PREDICTION, tool='interactions_compare')
def interactions_compare_route():
    """Two finished fingerprints, for callers that already hold bit strings.

    The page does not use this: two fingerprints built independently cover
    different residue sets and this refuses them, which is correct and also
    useless from a form. The page posts both contact lists to /interactions
    instead and lets the server pick a shared residue order. This stays for
    a caller that already has two fingerprints over a known common order.
    """
    data = body()
    try:
        return jsonify(tools_chem.compare_fingerprints(
            data.get('first'), data.get('second')))
    except tools_chem.ToolError as e:
        return _tool_error(e)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5001)), threaded=True)
