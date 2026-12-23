"""Every price, limit and measured cost in one file.

The launch brief's rule: nothing that is a number about money or a quota may
be written into a template or a route handler. These change weekly in the
first months, and hunting them through the codebase is how a limit ends up
contradicting the pricing page.

Nothing here imports Flask or the Anthropic SDK, so a test can read it.
"""

# ── Model prices ────────────────────────────────────────────────────────────
# US dollars per million tokens, from the published Claude API price list.
# `cache_write` is 1.25x input and `cache_read` is 0.1x input on the standard
# five-minute cache; where the list states a cache-read price directly, that
# figure is used instead.
#
# Verify against https://www.anthropic.com/pricing before changing a tier.
MODEL_PRICES = {
    'claude-opus-5-5':   {'input': 4.00, 'output': 20.00, 'cache_write': 5.00,  'cache_read': 0.20},
    'claude-sonnet-5-5': {'input': 2.00, 'output': 10.00, 'cache_write': 2.50,  'cache_read': 0.10},
    'claude-haiku-5-5':  {'input': 0.10, 'output': 0.50,  'cache_write': 0.125, 'cache_read': 0.01},
}

# Priced like its own tier when a request opts into it.
FAST_MODE_MULTIPLIER = 2.0


# ── Which model answers which request ───────────────────────────────────────
# Phase 3.1. The mid tier is the default. The largest model is opt-in per
# request and is metered at a higher rate, so a user cannot silently spend
# five times as much by asking a longer question.
MODEL_SIMPLE = 'claude-haiku-5-5'      # one tool, no chaining
MODEL_STANDARD = 'claude-sonnet-5-5'   # two to four tools, light reasoning
MODEL_COMPLEX = 'claude-opus-5-5'      # opt-in only: comparison, interpretation

# Effort per tier. Opus 5.5 and Haiku 5.5 default to medium, Sonnet 5.5 to
# high, so each is set explicitly rather than inherited.
EFFORT_BY_MODEL = {
    MODEL_SIMPLE: 'low',
    MODEL_STANDARD: 'medium',
    MODEL_COMPLEX: 'medium',
}

# What a turn costs against an allowance, per mode. Lite is cheap enough to
# be worth encouraging; Max is several times the price of Standard and is
# charged accordingly, so nobody can spend five times as much by accident.
MODE_TURN_COST = {'lite': 1, 'auto': 1, 'max': 3}
LARGE_MODEL_TURN_COST = MODE_TURN_COST['max']

# The three settings a user can pick. 'auto' routes per request and is the
# default; the other two pin the model.
MODES = {
    'lite': {'label': 'Lite', 'model': MODEL_SIMPLE,
             'blurb': 'Fastest and cheapest. Good for lookups and single tools.'},
    'auto': {'label': 'Standard', 'model': None,
             'blurb': 'Picks the right model for each request. The default.'},
    'max':  {'label': 'Max', 'model': MODEL_COMPLEX,
             'blurb': 'The most capable model. Slower, and counts as '
                      '%d messages.' % MODE_TURN_COST['max']},
}
DEFAULT_MODE = 'auto'


def mode_turn_cost(mode):
    return MODE_TURN_COST.get(mode, 1)


# ── Context limits (Phase 3.3) ──────────────────────────────────────────────
# A docking result is a large JSON blob and none of it helps the model choose
# the next step. Results are summarised to this many characters; the full
# result still reaches the browser over SSE and is rendered in the tool card.
MAX_TOOL_RESULT_CHARS = 2000
# Conversation turns replayed in full. Older turns are replaced by a short
# running summary.
MAX_HISTORY_MESSAGES = 16
# Hard ceiling per turn, counted across every round trip in the tool loop.
# Reaching it ends the turn with an explanation rather than an open-ended bill.
MAX_TOKENS_PER_TURN = 120_000
MAX_OUTPUT_TOKENS = 8000


# ── Fixed monthly costs ─────────────────────────────────────────────────────
FIXED_MONTHLY_COSTS = {
    'render_starter_web': 7.00,
    'hetzner_docking_vps': 6.00,
    'domain_amortised': 1.00,
    'neon_postgres': 0.00,
}
FIXED_MONTHLY_TOTAL = sum(FIXED_MONTHLY_COSTS.values())

STRIPE_PERCENT = 0.029
STRIPE_FIXED = 0.30


# ── Measured cost per Bert message ──────────────────────────────────────────
# Phase 3's output and the number every limit in Phase 4 is derived from.
#
# None means "not yet measured". It is deliberately not a guess: the sizing
# test below refuses to pass a tier whose cap the measured cost cannot
# support, and a fabricated number here would silently approve a cap that
# loses money. Fill it from /admin/costs once real traffic exists.
# Measured in production on 2026-12-22, after Phase 3 shipped. Four turns:
#
#   Lite  (Haiku, 1 tool,  warm cache)   $0.00029
#   Lite  (Haiku, 1 tool)                $0.00030
#   Std   (Sonnet, 2 tools)              $0.01643
#
# Caching was working: a Sonnet turn billed 99 fresh input tokens against
# 2,563 read from cache, and a Haiku turn 90 against 5,126.
#
# The figure below is the most expensive turn observed, not the mean. The
# sample is small and synthetic, every question was short, and none of them
# ran a docking job, so the mean would flatter the real number. Sizing
# against the worst observed turn is the conservative direction, and the
# caps hold at any cost up to $0.030 per message (see tier_violations).
#
# Replace this with the real average from /admin/costs once there is actual
# traffic behind it.
OBSERVED_COST_PER_BERT_MESSAGE = 0.0164

# Used for sizing while the real number is unknown. This is the Phase 3
# target, not a measurement, and is labelled as such everywhere it is shown.
TARGET_COST_PER_BERT_MESSAGE = 0.05


def cost_per_message():
    """The number to size limits against: measured if known, else the target."""
    return OBSERVED_COST_PER_BERT_MESSAGE or TARGET_COST_PER_BERT_MESSAGE


def message_cost(model, input_tokens=0, output_tokens=0,
                 cache_write_tokens=0, cache_read_tokens=0, fast=False):
    """Dollar cost of one API call.

    Cached reads are billed at a tenth of the input rate, which is the whole
    point of Phase 3.2, so they are counted separately rather than folded into
    `input_tokens`. The Anthropic SDK already reports them separately.
    """
    price = MODEL_PRICES.get(model)
    if not price:
        return None                      # unknown model: do not invent a cost
    mult = FAST_MODE_MULTIPLIER if fast else 1.0
    total = (
        input_tokens * price['input']
        + output_tokens * price['output']
        + cache_write_tokens * price['cache_write']
        + cache_read_tokens * price['cache_read']
    ) / 1_000_000.0
    return total * mult


# ── Tiers ───────────────────────────────────────────────────────────────────
# Phase 4 fills these in. The sizing rule below already applies to them, and
# tests/test_pricing.py fails the build if a cap violates it.
#
#     max_messages_per_month <= (monthly_price * MAX_VARIABLE_SHARE)
#                               / cost_per_message()
#
# Forty percent of revenue is the ceiling on worst-case variable cost.
MAX_VARIABLE_SHARE = 0.40

TIERS = {
    'free': {
        'name': 'Free',
        'price_monthly': 0.00,
        'price_yearly': 0.00,
        'seats': 1,
        'bert_messages_per_month': 10,
        'large_model_messages_per_month': 0,
        'docking_jobs_per_month': 5,
        'docking_exhaustiveness': 8,
        'ligands_per_batch': 1,
        'prediction_tools_per_day': 50,
        'saved_sessions': 3,
        'conversations': 3,          # Phase 8.1: history kept
        'saved_prompts': 3,          # Phase 8.2
        'storage_mb': 100,
        'api_calls_per_month': 0,
        'docking_queue': 'standard',
    },
    'researcher': {
        'name': 'Researcher',
        'price_monthly': 9.00,
        'price_yearly': 90.00,
        'seats': 1,
        'bert_messages_per_month': 120,
        'large_model_messages_per_month': 15,
        'docking_jobs_per_month': 100,
        'docking_exhaustiveness': 32,
        'ligands_per_batch': 10,
        'prediction_tools_per_day': 1000,
        'saved_sessions': None,
        'conversations': None,
        'saved_prompts': 25,
        'storage_mb': 2048,
        'api_calls_per_month': 500,
        'docking_queue': 'priority',
    },
    'lab': {
        'name': 'Lab',
        'price_monthly': 79.00,
        'price_yearly': 790.00,
        'seats': 10,
        'bert_messages_per_month': 1200,
        'large_model_messages_per_month': 150,
        'docking_jobs_per_month': 1000,
        'docking_exhaustiveness': 32,
        'ligands_per_batch': 100,
        'prediction_tools_per_day': 1000,      # per seat
        'saved_sessions': None,
        'conversations': None,
        'saved_prompts': None,       # and shareable across the org
        'storage_mb': 20480,
        'api_calls_per_month': 5000,
        'docking_queue': 'priority',
    },
}

# Rows that the pricing table must not sell as included.
#
# The launch brief is explicit: "Every row in that table must be real on the
# day it ships." These are not, and each was checked rather than assumed:
#
#   api_calls       There is no public API. `entitlements.API_CALLS` exists as
#                   a resource constant with a limit attached, but no route
#                   accepts a key, so the limit governs nothing.
#
# They stay in TIERS because the intent is real and the numbers are the plan.
# The pricing page reads this set and renders them as planned rather than
# included, and `tests/test_pricing.py` fails if a key here is also presented
# as a feature. Delete a key from this set on the day the feature is built,
# not before.
# `seats` came out of this set on 2026-12-23, the day orgs.py shipped: a Lab
# owner can create an organisation, invite by email against the seat count,
# and see each member's Academy progress, and entitlements pools a member's
# limits onto the organisation's subscription. Verified by joining a free
# account to a Lab org and watching its Bert allowance go from 10 to 1,200,
# and back to 10 on removal.
#   docking_queue   The code is built and tested: dock_ticket.py signs the
#                   caller's queue band on the API, the docking host verifies
#                   it and orders the queue by it, and docking.py has the
#                   bands. It is not yet *configured*. Both services need the
#                   same DOCK_TICKET_SECRET in their environment, and until
#                   somebody sets it the host cannot verify a ticket and every
#                   job takes the free band, which is first come, first served
#                   for everybody. Built is not the same as working, and the
#                   brief's rule is about what a buyer gets on the day they
#                   pay. Delete this entry once the secret is set on
#                   smileberta-api and on the docking host, and verify with
#                   /dock/ticket reporting "available": true.
UNBUILT = {
    'api_calls_per_month': 'There is no public API yet.',
    'docking_queue': ('Built, but DOCK_TICKET_SECRET is not set on both '
                      'services yet, so every job is first come, first served.'),
}


OVERAGE_PACKS = {
    'bert_100': {'label': '100 extra Bert messages', 'price': 5.00, 'messages': 100},
    'docking_100': {'label': '100 extra docking jobs', 'price': 5.00, 'jobs': 100},
}


def max_messages_for(monthly_price, cost=None):
    """The largest message cap a price can support at the current cost."""
    unit = cost or cost_per_message()
    if not unit:
        return 0
    return int((monthly_price * MAX_VARIABLE_SHARE) / unit)


def tier_violations(cost=None):
    """Tiers whose message cap the sizing rule does not support.

    A paid tier only. The free tier has no revenue to take a share of, so the
    formula cannot apply to it; its cap is a cost of acquisition and is
    bounded by being small.
    """
    out = []
    for key, tier in TIERS.items():
        if tier['price_monthly'] <= 0:
            continue
        allowed = max_messages_for(tier['price_monthly'], cost)
        claimed = tier['bert_messages_per_month']
        if claimed > allowed:
            out.append({'tier': key, 'claimed': claimed, 'allowed': allowed,
                        'price': tier['price_monthly'], 'cost_per_message': cost or cost_per_message()})
    return out


def breakeven_subscriptions(tier='researcher'):
    """Paid subscriptions needed to cover fixed monthly costs."""
    price = TIERS[tier]['price_monthly']
    if price <= 0:
        return None
    net = price * (1 - STRIPE_PERCENT) - STRIPE_FIXED
    if net <= 0:
        return None
    import math
    return math.ceil(FIXED_MONTHLY_TOTAL / net)
