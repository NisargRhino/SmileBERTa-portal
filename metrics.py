"""Phase 10.1: the numbers that say whether this is a business.

Every figure here is computed from rows that already exist: users,
usage_events, subscriptions and bert_messages. Nothing is estimated and
nothing is rounded up. Where a number cannot be computed yet, the field says
so rather than showing a zero that reads like a measurement.

The definitions are stated in the output alongside the values, because a
metric whose definition is not written down drifts within a month.
"""
import datetime as _dt

from config import pricing as PRICING

# Activation: ran a real tool within 24 hours of signing up. The brief names
# this one specifically, and the window is part of the definition.
ACTIVATION_HOURS = 24
ACTIVE_DAYS = 7                 # "weekly active" means active in the last 7 days

DEFINITIONS = {
    'signups': 'Accounts created in the period.',
    'activation': ('Share of accounts that ran a metered tool within %d hours of '
                   'signing up.' % ACTIVATION_HOURS),
    'weekly_active': 'Accounts that ran a metered tool in the last %d days.' % ACTIVE_DAYS,
    'conversion': 'Share of all accounts currently on a paid plan.',
    'mrr': 'Monthly recurring revenue from active subscriptions, yearly plans divided by 12.',
    'churn': 'Paid subscriptions cancelled or lapsed in the last 30 days, over paid '
             'subscriptions at the start of that window.',
    'cost_per_user': 'Measured Bert API spend in the period divided by active accounts. '
                     'Hosting is not included because it is fixed, not per user.',
    'gross_margin': 'MRR minus measured Bert spend for the last 30 days, over MRR.',
}


def _utcnow():
    return _dt.datetime.now(_dt.timezone.utc)


def _iso(d):
    return d.strftime('%Y-%m-%d %H:%M:%S')


def _scalar(conn, sql, params=(), key='n', default=0):
    row = conn.one(sql, params)
    if not row:
        return default
    value = row.get(key)
    return default if value is None else value


def signups_per_week(conn, weeks=12):
    """Signups bucketed by ISO week, oldest first."""
    start = _utcnow() - _dt.timedelta(weeks=weeks)
    rows = conn.all('SELECT created_at FROM users WHERE created_at >= ?', (_iso(start),))
    buckets = {}
    for r in rows:
        created = _parse(r['created_at'])
        if not created:
            continue
        monday = created - _dt.timedelta(days=created.weekday())
        buckets[monday.strftime('%Y-%m-%d')] = buckets.get(monday.strftime('%Y-%m-%d'), 0) + 1
    out = []
    cursor = _utcnow() - _dt.timedelta(weeks=weeks)
    cursor -= _dt.timedelta(days=cursor.weekday())
    while cursor <= _utcnow():
        key = cursor.strftime('%Y-%m-%d')
        out.append({'week': key, 'signups': buckets.get(key, 0)})
        cursor += _dt.timedelta(weeks=1)
    return out


def _parse(value):
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        return value if value.tzinfo else value.replace(tzinfo=_dt.timezone.utc)
    text = str(value).strip().replace('T', ' ')
    for fmt in ('%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d'):
        try:
            return _dt.datetime.strptime(text[:26], fmt).replace(tzinfo=_dt.timezone.utc)
        except ValueError:
            continue
    return None


def activation(conn):
    """Share of accounts that ran something within the activation window.

    Computed per user rather than with a join, because the comparison is
    between two timestamps on different tables and SQLite and Postgres
    disagree about date arithmetic. Correctness first; this is an admin page
    read once a week, not a hot path.
    """
    users = conn.all('SELECT id, created_at FROM users')
    if not users:
        return {'users': 0, 'activated': 0, 'percent': None}
    activated = 0
    for u in users:
        created = _parse(u['created_at'])
        if not created:
            continue
        cutoff = created + _dt.timedelta(hours=ACTIVATION_HOURS)
        hit = conn.one('SELECT 1 AS n FROM usage_events WHERE user_id = ? '
                       'AND created_at <= ? LIMIT 1', (u['id'], _iso(cutoff)))
        if hit:
            activated += 1
    return {
        'users': len(users),
        'activated': activated,
        'percent': round(100.0 * activated / len(users), 1),
    }


def weekly_active(conn):
    since = _utcnow() - _dt.timedelta(days=ACTIVE_DAYS)
    n = _scalar(conn, 'SELECT COUNT(DISTINCT user_id) AS n FROM usage_events '
                      'WHERE user_id IS NOT NULL AND created_at >= ?', (_iso(since),))
    return int(n)


def paid_counts(conn):
    """Active paid subscriptions by plan."""
    rows = conn.all("SELECT plan, COUNT(*) AS n FROM subscriptions "
                    "WHERE status IN ('active', 'trialing', 'past_due') "
                    "AND plan != 'free' GROUP BY plan")
    return {r['plan']: int(r['n']) for r in rows}


def mrr(conn):
    """Monthly recurring revenue, with yearly plans spread over twelve months.

    A yearly subscription is not twelve times the monthly price, so counting
    it as one month of revenue would overstate MRR by an order of magnitude in
    the month it was sold.
    """
    counts = paid_counts(conn)
    total = 0.0
    breakdown = {}
    for plan, n in counts.items():
        tier = PRICING.TIERS.get(plan)
        if not tier:
            continue
        monthly = float(tier['price_monthly'])
        breakdown[plan] = {'subscriptions': n, 'price_monthly': monthly,
                           'mrr': round(monthly * n, 2)}
        total += monthly * n
    return {'total': round(total, 2), 'by_plan': breakdown,
            'note': 'Yearly subscriptions are counted at their monthly equivalent.'}


def conversion(conn):
    users = int(_scalar(conn, 'SELECT COUNT(*) AS n FROM users'))
    paid = sum(paid_counts(conn).values())
    return {'users': users, 'paid': paid,
            'percent': round(100.0 * paid / users, 2) if users else None}


def churn(conn, days=30):
    since = _utcnow() - _dt.timedelta(days=days)
    lost = int(_scalar(conn,
                       "SELECT COUNT(*) AS n FROM subscriptions WHERE plan != 'free' "
                       "AND status IN ('canceled', 'cancelled', 'unpaid', 'incomplete_expired') "
                       "AND updated_at >= ?", (_iso(since),)))
    active = sum(paid_counts(conn).values())
    base = active + lost
    return {'lost': lost, 'base': base, 'days': days,
            'percent': round(100.0 * lost / base, 2) if base else None}


def bert_spend(conn, days=30):
    """Measured Bert API spend, from the per-message cost ledger."""
    since = _utcnow() - _dt.timedelta(days=days)
    total = _scalar(conn, 'SELECT COALESCE(SUM(cost_usd), 0) AS n FROM bert_messages '
                          'WHERE created_at >= ?', (_iso(since),))
    messages = int(_scalar(conn, 'SELECT COUNT(*) AS n FROM bert_messages '
                                 'WHERE created_at >= ?', (_iso(since),)))
    return {'usd': round(float(total or 0), 4), 'messages': messages, 'days': days,
            'per_message': round(float(total or 0) / messages, 5) if messages else None}


def unit_economics(conn):
    """Cost and margin per user, from measured spend only."""
    spend = bert_spend(conn)
    active = weekly_active(conn)
    revenue = mrr(conn)['total']
    cost_per_user = round(spend['usd'] / active, 4) if active else None
    margin = None
    if revenue > 0:
        margin = round(100.0 * (revenue - spend['usd']) / revenue, 1)
    return {
        'bert_spend_30d': spend['usd'],
        'active_users': active,
        'cost_per_active_user': cost_per_user,
        'mrr': revenue,
        'gross_margin_percent': margin,
        'note': ('Hosting is a fixed cost and is deliberately excluded from cost per '
                 'user. Only measured Bert API spend is counted.'),
    }


def funnel(conn):
    """Where people fall out, in order."""
    users = int(_scalar(conn, 'SELECT COUNT(*) AS n FROM users'))
    ran = int(_scalar(conn, 'SELECT COUNT(DISTINCT user_id) AS n FROM usage_events '
                            'WHERE user_id IS NOT NULL'))
    saved = int(_scalar(conn, 'SELECT COUNT(DISTINCT user_id) AS n FROM items'))
    paid = sum(paid_counts(conn).values())
    steps = [('Signed up', users), ('Ran a tool', ran),
             ('Saved something', saved), ('Paid', paid)]
    out = []
    for i, (label, n) in enumerate(steps):
        prev = steps[i - 1][1] if i else n
        out.append({'step': label, 'count': n,
                    'of_previous': round(100.0 * n / prev, 1) if prev else None,
                    'of_total': round(100.0 * n / users, 1) if users else None})
    return out


def summary(conn):
    """Everything, with the definitions attached."""
    return {
        'generated_at': _iso(_utcnow()),
        'signups_per_week': signups_per_week(conn),
        'activation': activation(conn),
        'weekly_active': weekly_active(conn),
        'conversion': conversion(conn),
        'mrr': mrr(conn),
        'churn': churn(conn),
        'bert_spend': bert_spend(conn),
        'unit_economics': unit_economics(conn),
        'funnel': funnel(conn),
        'breakeven': PRICING.breakeven_subscriptions(),
        'definitions': DEFINITIONS,
    }
