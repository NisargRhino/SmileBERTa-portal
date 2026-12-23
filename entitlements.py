"""What an account is allowed to do, and how much of it is left.

Phase 4.4 and 5.3. `get_entitlements` is the only path to a limit. Nothing
else may ask `plan == 'researcher'`: that check, scattered, is how a tier ends
up meaning different things on different routes.

Two rules from the brief are load-bearing here:

* **Fail closed.** If the meter cannot be read, the call is denied. An open
  meter is an unbounded bill. The one exception is a resource whose marginal
  cost is zero, where a database blip would otherwise take the whole site
  down for no saving; those fail open and say so in the record.
* **The period is the subscription anniversary**, not the calendar month, so
  somebody who subscribes on the 20th gets a month from the 20th.
"""
import threading
import time
from datetime import datetime, timedelta, timezone

import db
from config import pricing as P

# Resources that are metered. The key is what usage_events.resource holds.
BERT = 'bert_messages'
BERT_LARGE = 'large_model_messages'
DOCKING = 'docking_jobs'
PREDICTION = 'prediction_tools'
API_CALLS = 'api_calls'

# Which plan field caps each resource, and over what window.
LIMIT_FIELDS = {
    BERT: ('bert_messages_per_month', 'period'),
    BERT_LARGE: ('large_model_messages_per_month', 'period'),
    DOCKING: ('docking_jobs_per_month', 'period'),
    PREDICTION: ('prediction_tools_per_day', 'day'),
    API_CALLS: ('api_calls_per_month', 'period'),
}

# Marginal cost of one unit. A resource that costs nothing to serve is capped
# only to stop abuse, so it is the one case that fails open.
ZERO_MARGINAL_COST = {PREDICTION}


class LimitExceeded(Exception):
    """Raised when a call would go past an allowance."""

    def __init__(self, resource, state):
        self.resource = resource
        self.state = state
        super().__init__('%s limit reached' % resource)


class MeterUnavailable(Exception):
    """The ledger could not be read, and the resource costs real money."""


# ── Plan lookup ─────────────────────────────────────────────────────────────

def _now():
    return datetime.now(timezone.utc)


# A failed payment starts a grace period rather than cutting access off.
# Dunning is the provider's job; this is only how long we keep serving while
# it retries.
GRACE_DAYS = 7


def _as_dt(value):
    if value is None or isinstance(value, datetime):
        return value if value is None or value.tzinfo else (
            value.replace(tzinfo=timezone.utc) if value else None)
    try:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _row_plan(row):
    """The plan a subscription actually entitles its owner to right now.

    Three rules the brief is explicit about:

    * `past_due` keeps full access for GRACE_DAYS, then falls back to Free.
      Cutting someone off on the first failed charge loses the customer and
      the retry that would have succeeded.
    * A cancelled subscription keeps access to the end of the paid period.
      They paid for it.
    * Dropping to Free never deletes anything. Over-cap data goes read-only,
      which is handled where storage is enforced, not here.
    """
    row = row or {}
    plan = row.get('plan') or 'free'
    if plan not in P.TIERS:
        return 'free'
    status = (row.get('status') or 'active').lower()

    if status in ('canceled', 'cancelled', 'unpaid', 'incomplete_expired'):
        end = _as_dt(row.get('current_period_end'))
        return plan if (end and end > _now()) else 'free'

    if status == 'past_due':
        since = _as_dt(row.get('updated_at')) or _as_dt(row.get('current_period_end'))
        if since and _now() - since > timedelta(days=GRACE_DAYS):
            return 'free'
        return plan

    if status in ('active', 'trialing'):
        return plan
    return 'free'


def subscription_for(user_id):
    """The user's own subscription, or their organisation's."""
    if not user_id:
        return None
    with db.connect() as conn:
        row = conn.one(
            'SELECT * FROM subscriptions WHERE user_id = ? AND plan != ? '
            'ORDER BY id DESC LIMIT 1', (user_id, 'free'))
        if row:
            return dict(row)
        member = conn.one('SELECT org_id FROM org_members WHERE user_id = ? LIMIT 1',
                          (user_id,))
        if member and member['org_id']:
            org_sub = conn.one(
                'SELECT * FROM subscriptions WHERE org_id = ? AND plan != ? '
                'ORDER BY id DESC LIMIT 1', (member['org_id'], 'free'))
            if org_sub:
                return dict(org_sub)
    return None


def period_bounds(sub):
    """(start, end) of the current billing period, in UTC.

    Anchored on the subscription anniversary. Without a subscription there is
    no anniversary, so the free tier falls back to a rolling 30-day window
    rather than a calendar month: a calendar reset would hand everyone a fresh
    allowance at midnight on the 1st.
    """
    now = _now()
    if sub and sub.get('current_period_start'):
        start = sub['current_period_start']
        if isinstance(start, str):
            try:
                start = datetime.fromisoformat(start.replace('Z', '+00:00'))
            except ValueError:
                start = None
        if start:
            if start.tzinfo is None:
                start = start.replace(tzinfo=timezone.utc)
            end = sub.get('current_period_end')
            if isinstance(end, str):
                try:
                    end = datetime.fromisoformat(end.replace('Z', '+00:00'))
                except ValueError:
                    end = None
            if end and end.tzinfo is None:
                end = end.replace(tzinfo=timezone.utc)
            return start, (end or start + timedelta(days=30))
    return now - timedelta(days=30), now


def get_entitlements(user=None, user_id=None):
    """The single source of truth for what an account may do.

    Returns the plan, its limits, the organisation it pools with, and the
    window those limits are measured over. Callers ask this and nothing else.
    """
    uid = user_id or (user or {}).get('id')
    sub = None
    org_id = None
    try:
        sub = subscription_for(uid)
        if sub:
            org_id = sub.get('org_id')
    except Exception:
        sub = None              # no subscription table yet, or DB down: free

    plan = _row_plan(sub)
    tier = dict(P.TIERS[plan])
    start, end = period_bounds(sub)
    return {
        'plan': plan,
        'name': tier['name'],
        'limits': tier,
        'org_id': org_id,
        'pooled': bool(org_id),
        'period_start': start,
        'period_end': end,
        'status': (sub or {}).get('status', 'active'),
        'cancel_at_period_end': bool((sub or {}).get('cancel_at_period_end')),
        'payment_problem': (sub or {}).get('status') == 'past_due',
        'downgraded': bool(sub) and plan == 'free' and (sub or {}).get('plan') != 'free',
    }


# ── Usage ───────────────────────────────────────────────────────────────────
# A short in-process cache so the limit check is not a database round trip on
# every call. Deliberately brief: a stale allowance is a small overshoot, and
# a long one would let a burst sail past the cap.
_CACHE_TTL = 10.0
_cache = {}
_cache_lock = threading.Lock()


def _cache_key(scope, resource):
    return '%s|%s' % (scope, resource)


def invalidate(scope, resource):
    with _cache_lock:
        _cache.pop(_cache_key(scope, resource), None)


def invalidate_all():
    """Drop the whole usage cache.

    Joining or leaving an organisation changes which subscription a user
    resolves to, and so every one of their limits at once. Targeting that
    user's entries is not possible from here: cache keys are scoped by
    'org:<id>' when pooled and 'id:<ident>' otherwise, and the ident is the
    metering identity, which this module is not given. Calling invalidate()
    with a resource of None would pop 'scope|None', a key nothing writes, and
    would look like a flush while doing nothing.

    Flushing everything is correct and cheap: the cache holds one small row
    per scope and resource, its TTL is ten seconds anyway, and a membership
    change is rare. The alternative is a member who was just given a Lab seat
    still seeing free limits with no way to know to wait.
    """
    with _cache_lock:
        _cache.clear()


def _window_start(resource, ent):
    if LIMIT_FIELDS[resource][1] == 'day':
        now = _now()
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    return ent['period_start']


def used(resource, ident, ent):
    """Units consumed in the current window.

    Pooled for an organisation, per identity otherwise. A cached value is
    returned when it is fresh enough.
    """
    scope = 'org:%s' % ent['org_id'] if ent['pooled'] else 'id:%s' % ident
    key = _cache_key(scope, resource)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > time.time():
            return hit[1]

    since = _window_start(resource, ent)
    with db.connect() as conn:
        if ent['pooled']:
            row = conn.one(
                'SELECT COALESCE(SUM(units), 0) AS n FROM usage_events '
                'WHERE org_id = ? AND resource = ? AND created_at >= ?',
                (ent['org_id'], resource, since))
        else:
            row = conn.one(
                'SELECT COALESCE(SUM(units), 0) AS n FROM usage_events '
                'WHERE ident = ? AND resource = ? AND created_at >= ?',
                (ident, resource, since))
    total = int((row or {}).get('n') or 0)
    with _cache_lock:
        _cache[key] = (time.time() + _CACHE_TTL, total)
    return total


def granted(resource, ent, user_id):
    """Extra units bought on top of the plan."""
    try:
        with db.connect() as conn:
            if ent['pooled']:
                row = conn.one(
                    'SELECT COALESCE(SUM(units - used), 0) AS n FROM overage_grants '
                    'WHERE org_id = ? AND resource = ?', (ent['org_id'], resource))
            else:
                row = conn.one(
                    'SELECT COALESCE(SUM(units - used), 0) AS n FROM overage_grants '
                    'WHERE user_id = ? AND resource = ?', (user_id, resource))
        return max(0, int((row or {}).get('n') or 0))
    except Exception:
        return 0


def state(resource, ident, user=None, user_id=None, ent=None):
    """{'limit', 'used', 'remaining', 'allowed', 'warn', ...} for a resource."""
    ent = ent or get_entitlements(user, user_id)
    field, window = LIMIT_FIELDS[resource]
    limit = ent['limits'].get(field)
    uid = user_id or (user or {}).get('id')

    if limit is None:                       # unlimited on this plan
        return {'resource': resource, 'limit': None, 'used': None, 'remaining': None,
                'allowed': True, 'warn': False, 'plan': ent['plan'],
                'window': window, 'resets_at': ent['period_end'], 'pooled': ent['pooled']}

    try:
        consumed = used(resource, ident, ent)
    except Exception as exc:
        if resource in ZERO_MARGINAL_COST:
            # Costs nothing to serve, so a ledger outage must not take it
            # down. Recorded as unmetered rather than silently allowed.
            return {'resource': resource, 'limit': limit, 'used': None,
                    'remaining': None, 'allowed': True, 'warn': False,
                    'plan': ent['plan'], 'window': window, 'degraded': True,
                    'resets_at': ent['period_end'], 'pooled': ent['pooled']}
        raise MeterUnavailable(str(exc))

    extra = granted(resource, ent, uid)
    total = limit + extra
    remaining = max(0, total - consumed)
    return {
        'resource': resource, 'limit': limit, 'granted': extra, 'total': total,
        'used': consumed, 'remaining': remaining, 'allowed': remaining > 0,
        'warn': total > 0 and consumed >= total * 0.8,
        'plan': ent['plan'], 'window': window,
        'resets_at': ent['period_end'], 'pooled': ent['pooled'],
    }


def check(resource, ident, user=None, user_id=None, units=1, ent=None):
    """Raise unless `units` of `resource` may be consumed. Fails closed."""
    st = state(resource, ident, user=user, user_id=user_id, ent=ent)
    if st['limit'] is None:
        return st
    if st['remaining'] is not None and st['remaining'] < units:
        raise LimitExceeded(resource, st)
    return st


def record(resource, ident, user=None, user_id=None, units=1, tool=None,
           cost_estimate=None, ent=None):
    """Write a usage event. Called after the work succeeded."""
    ent = ent or get_entitlements(user, user_id)
    uid = user_id or (user or {}).get('id')
    with db.connect() as conn:
        conn.execute(
            'INSERT INTO usage_events (user_id, org_id, ident, resource, tool, units, '
            'cost_estimate) VALUES (?, ?, ?, ?, ?, ?, ?)',
            (uid, ent['org_id'], ident, resource, tool, units, cost_estimate))
        conn.commit()
    scope = 'org:%s' % ent['org_id'] if ent['pooled'] else 'id:%s' % ident
    invalidate(scope, resource)


def summary(ident, user=None, user_id=None):
    """Every metered resource at once, for the usage meter in the UI."""
    ent = get_entitlements(user, user_id)
    out = {'plan': ent['plan'], 'name': ent['name'], 'pooled': ent['pooled'],
           'period_end': ent['period_end'].isoformat() if ent['period_end'] else None,
           'resources': {}}
    for resource in LIMIT_FIELDS:
        try:
            st = state(resource, ident, user=user, user_id=user_id, ent=ent)
        except MeterUnavailable:
            st = {'resource': resource, 'limit': None, 'used': None,
                  'remaining': None, 'allowed': False, 'degraded': True}
        st = dict(st)
        if hasattr(st.get('resets_at'), 'isoformat'):
            st['resets_at'] = st['resets_at'].isoformat()
        out['resources'][resource] = st
    return out
