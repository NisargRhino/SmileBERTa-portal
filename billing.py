"""Stripe: checkout, the customer portal, and the webhooks that are the truth.

Phase 5. Three rules from the brief are load-bearing:

* **Webhooks are the source of truth, not the redirect back from Checkout.**
  A user who closes the tab after paying must still get what they paid for,
  and a user who edits the success URL must not.
* **Handlers are idempotent.** Stripe retries. A double-grant is a real bug,
  so every event id is recorded before it is acted on.
* **Never delete their data on downgrade.** Access runs to the end of the
  paid period and then drops to Free; what they saved stays.

The whole module is dark without `STRIPE_SECRET_KEY`. `available()` reports
why, so the pricing page can say "not live yet" instead of showing a button
that fails.
"""
import json
import os
import time

import db
from config import pricing as P

SECRET_KEY = os.environ.get('STRIPE_SECRET_KEY', '').strip()
PUBLISHABLE_KEY = os.environ.get('STRIPE_PUBLISHABLE_KEY', '').strip()
WEBHOOK_SECRET = os.environ.get('STRIPE_WEBHOOK_SECRET', '').strip()
SITE_URL = os.environ.get('SITE_URL', 'https://smileberta-web.onrender.com').rstrip('/')

# Price ids are created in the Stripe dashboard and set here. A plan with no
# price id cannot be bought, and the pricing page shows it as unavailable
# rather than offering a button that 500s.
PRICE_IDS = {
    ('researcher', 'monthly'): os.environ.get('STRIPE_PRICE_RESEARCHER_MONTHLY', '').strip(),
    ('researcher', 'yearly'): os.environ.get('STRIPE_PRICE_RESEARCHER_YEARLY', '').strip(),
    ('lab', 'monthly'): os.environ.get('STRIPE_PRICE_LAB_MONTHLY', '').strip(),
    ('lab', 'yearly'): os.environ.get('STRIPE_PRICE_LAB_YEARLY', '').strip(),
}
PACK_PRICE_IDS = {
    'bert_100': os.environ.get('STRIPE_PRICE_PACK_BERT', '').strip(),
    'docking_100': os.environ.get('STRIPE_PRICE_PACK_DOCKING', '').strip(),
}

# How long access survives a failed payment. Dunning is Stripe's job; this is
# only the window in which we keep serving while it retries.
GRACE_DAYS = 7

_sdk = {'mod': None}


class BillingError(Exception):
    pass


def _stripe():
    """The SDK, imported lazily. This process runs in a 512 MB tier."""
    if _sdk['mod'] is None:
        try:
            import stripe                     # noqa: PLC0415 — deferred on purpose
        except ImportError as e:
            raise BillingError('The Stripe library is not installed on this server.') from e
        stripe.api_key = SECRET_KEY
        _sdk['mod'] = stripe
    return _sdk['mod']


def available():
    """Whether checkout can run, and if not, why.

    A feature flag with a reason attached. The brief's rule is that a dark
    feature beats a dead button, and a reason beats a silent one.
    """
    if not SECRET_KEY:
        return {'available': False, 'reason': 'no_key',
                'message': 'Payments are not switched on for this deployment yet.'}
    try:
        import stripe                         # noqa: F401,PLC0415
    except ImportError:
        return {'available': False, 'reason': 'no_sdk',
                'message': 'The Stripe library is not installed on this server.'}
    missing = [f'{plan}/{cadence}' for (plan, cadence), pid in PRICE_IDS.items() if not pid]
    return {
        'available': not missing,
        'reason': 'missing_prices' if missing else None,
        'missing_prices': missing,
        'test_mode': SECRET_KEY.startswith('sk_test_'),
        'webhook_configured': bool(WEBHOOK_SECRET),
        'publishable_key': PUBLISHABLE_KEY or None,
        'message': ('Some prices are not configured: %s' % ', '.join(missing)) if missing else None,
    }


def buyable_plans():
    """What the pricing page may offer a button for."""
    out = {}
    for (plan, cadence), pid in PRICE_IDS.items():
        if pid:
            out.setdefault(plan, []).append(cadence)
    return out


# ── Customers ───────────────────────────────────────────────────────────────

def _customer_id(user):
    """Stripe customer for this user, created once and then reused."""
    with db.connect() as conn:
        row = conn.one('SELECT provider_customer_id FROM subscriptions '
                       'WHERE user_id = ? AND provider_customer_id IS NOT NULL '
                       'ORDER BY id DESC LIMIT 1', (user['id'],))
    if row and row.get('provider_customer_id'):
        return row['provider_customer_id']

    stripe = _stripe()
    customer = stripe.Customer.create(
        email=user.get('username') if '@' in str(user.get('username', '')) else None,
        metadata={'smileberta_user_id': str(user['id']),
                  'username': str(user.get('username', ''))})
    with db.connect() as conn:
        conn.execute(
            'INSERT INTO subscriptions (user_id, plan, status, provider, '
            'provider_customer_id) VALUES (?, ?, ?, ?, ?)',
            (user['id'], 'free', 'incomplete', 'stripe', customer.id))
        conn.commit()
    return customer.id


# ── Checkout ────────────────────────────────────────────────────────────────

def checkout_url(user, plan, cadence='monthly'):
    """A hosted Stripe Checkout session.

    Hosted on purpose: it handles Link, Apple Pay, Google Pay, SCA and tax
    for free, and keeps card data entirely off this server. There is no card
    form in this codebase and there should never be one.
    """
    st = available()
    if not st['available']:
        raise BillingError(st['message'] or 'Payments are not available.')
    price_id = PRICE_IDS.get((plan, cadence))
    if not price_id:
        raise BillingError('That plan is not available for purchase yet.')

    stripe = _stripe()
    session = stripe.checkout.Session.create(
        mode='subscription',
        customer=_customer_id(user),
        line_items=[{'price': price_id, 'quantity': 1}],
        allow_promotion_codes=True,
        # The redirect is a convenience. The webhook is what grants access.
        success_url=f'{SITE_URL}/workspace?checkout=success',
        cancel_url=f'{SITE_URL}/pricing?checkout=cancelled',
        client_reference_id=str(user['id']),
        subscription_data={'metadata': {'smileberta_user_id': str(user['id']),
                                        'plan': plan}},
        metadata={'smileberta_user_id': str(user['id']), 'plan': plan,
                  'cadence': cadence},
    )
    return session.url


def pack_checkout_url(user, pack_id):
    """A one-off overage pack."""
    price_id = PACK_PRICE_IDS.get(pack_id)
    if not price_id:
        raise BillingError('That pack is not available yet.')
    pack = P.OVERAGE_PACKS.get(pack_id)
    if not pack:
        raise BillingError('Unknown pack.')
    stripe = _stripe()
    session = stripe.checkout.Session.create(
        mode='payment',
        customer=_customer_id(user),
        line_items=[{'price': price_id, 'quantity': 1}],
        success_url=f'{SITE_URL}/workspace?pack=success',
        cancel_url=f'{SITE_URL}/pricing?pack=cancelled',
        client_reference_id=str(user['id']),
        metadata={'smileberta_user_id': str(user['id']), 'pack': pack_id},
    )
    return session.url


def portal_url(user):
    """Stripe's own Customer Portal: cancel, upgrade, invoices, card."""
    st = available()
    if not st['available']:
        raise BillingError(st['message'] or 'Payments are not available.')
    stripe = _stripe()
    session = stripe.billing_portal.Session.create(
        customer=_customer_id(user),
        return_url=f'{SITE_URL}/workspace')
    return session.url


# ── Webhooks ────────────────────────────────────────────────────────────────

HANDLED = (
    'checkout.session.completed',
    'customer.subscription.created',
    'customer.subscription.updated',
    'customer.subscription.deleted',
    'invoice.paid',
    'invoice.payment_failed',
)


def verify(payload, signature):
    """Parse and authenticate a webhook. Raises on a bad signature."""
    if not WEBHOOK_SECRET:
        raise BillingError('No webhook secret configured, so events cannot be trusted.')
    stripe = _stripe()
    try:
        return stripe.Webhook.construct_event(payload, signature, WEBHOOK_SECRET)
    except Exception as e:
        raise BillingError('Webhook signature verification failed: %s' % e) from e


def _already_seen(event_id):
    """True if this event has been processed. Records it if not.

    The insert is the lock: the unique index on (provider, event_id) makes a
    concurrent retry fail rather than process twice.
    """
    try:
        with db.connect() as conn:
            conn.execute('INSERT INTO webhook_events (provider, event_id, event_type) '
                         'VALUES (?, ?, ?)', ('stripe', event_id, ''))
            conn.commit()
        return False
    except Exception:
        return True


def _plan_from_subscription(sub):
    """Map a Stripe subscription back to one of our plan keys."""
    meta_plan = (sub.get('metadata') or {}).get('plan')
    if meta_plan in P.TIERS:
        return meta_plan
    for item in (sub.get('items', {}) or {}).get('data', []):
        price_id = (item.get('price') or {}).get('id')
        for (plan, _cadence), pid in PRICE_IDS.items():
            if pid and pid == price_id:
                return plan
    return 'free'


def _ts(value):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(value)) if value else None


def _upsert_subscription(user_id, sub, plan, status):
    with db.connect() as conn:
        row = conn.one('SELECT id FROM subscriptions WHERE provider_subscription_id = ?',
                       (sub.get('id'),))
        fields = (plan, status, 'stripe', sub.get('customer'), sub.get('id'),
                  _ts(sub.get('current_period_start')), _ts(sub.get('current_period_end')),
                  1 if sub.get('cancel_at_period_end') else 0)
        if row:
            conn.execute(
                'UPDATE subscriptions SET plan = ?, status = ?, provider = ?, '
                'provider_customer_id = ?, provider_subscription_id = ?, '
                'current_period_start = ?, current_period_end = ?, '
                'cancel_at_period_end = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?',
                fields + (row['id'],))
        else:
            conn.execute(
                'INSERT INTO subscriptions (plan, status, provider, provider_customer_id, '
                'provider_subscription_id, current_period_start, current_period_end, '
                'cancel_at_period_end, user_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                fields + (user_id,))
        conn.commit()


def _user_id_for(obj):
    """Find our user from the event, by metadata first and customer second."""
    meta = obj.get('metadata') or {}
    for key in ('smileberta_user_id', 'client_reference_id'):
        val = meta.get(key) or obj.get(key)
        if val:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    customer = obj.get('customer')
    if customer:
        with db.connect() as conn:
            row = conn.one('SELECT user_id FROM subscriptions WHERE provider_customer_id = ? '
                           'AND user_id IS NOT NULL ORDER BY id DESC LIMIT 1', (customer,))
        if row:
            return row['user_id']
    return None


def _grant_pack(user_id, pack_id):
    pack = P.OVERAGE_PACKS.get(pack_id)
    if not pack or not user_id:
        return
    resource = 'bert_messages' if 'messages' in pack else 'docking_jobs'
    units = pack.get('messages') or pack.get('jobs') or 0
    with db.connect() as conn:
        conn.execute('INSERT INTO overage_grants (user_id, resource, units) VALUES (?, ?, ?)',
                     (user_id, resource, units))
        conn.commit()


def handle(event):
    """Apply one verified event. Idempotent; safe to call again."""
    event_id = event.get('id')
    kind = event.get('type')
    if not event_id or kind not in HANDLED:
        return {'ignored': kind}
    if _already_seen(event_id):
        return {'duplicate': event_id}

    obj = (event.get('data') or {}).get('object') or {}
    user_id = _user_id_for(obj)

    if kind == 'checkout.session.completed':
        if obj.get('mode') == 'payment':
            _grant_pack(user_id, (obj.get('metadata') or {}).get('pack'))
        # A subscription checkout also produces customer.subscription.created,
        # which is where the plan is written. Nothing to do here.

    elif kind in ('customer.subscription.created', 'customer.subscription.updated'):
        plan = _plan_from_subscription(obj)
        status = obj.get('status') or 'active'
        _upsert_subscription(user_id, obj, plan, status)

    elif kind == 'customer.subscription.deleted':
        # Access already ran to current_period_end. Drop to Free, keep data.
        _upsert_subscription(user_id, obj, 'free', 'canceled')

    elif kind == 'invoice.paid':
        _log(user_id, 'invoice_paid', {'amount': obj.get('amount_paid')})

    elif kind == 'invoice.payment_failed':
        # Keep access for the grace period and show a banner. Dunning is
        # Stripe's job; cutting access off on the first failure is not.
        _log(user_id, 'payment_failed', {'attempt': obj.get('attempt_count')})
        with db.connect() as conn:
            conn.execute("UPDATE subscriptions SET status = 'past_due', "
                         'updated_at = CURRENT_TIMESTAMP WHERE user_id = ?', (user_id,))
            conn.commit()

    with db.connect() as conn:
        conn.execute('UPDATE webhook_events SET event_type = ? WHERE event_id = ?',
                     (kind, event_id))
        conn.commit()
    return {'ok': True, 'type': kind, 'user_id': user_id}


def _log(user_id, kind, detail=None):
    try:
        with db.connect() as conn:
            conn.execute('INSERT INTO billing_events (user_id, kind, detail) VALUES (?, ?, ?)',
                         (user_id, kind, json.dumps(detail or {})))
            conn.commit()
    except Exception:
        pass
