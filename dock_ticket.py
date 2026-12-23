"""Signed queue tickets, so the docking host can honour a paid plan.

The docking service runs on its own VPS with no database, so it cannot look
up who is calling or what they pay. That is why `docking_queue: priority` sat
in `pricing.UNBUILT`: the queue has always been a priority queue, but on the
host that actually runs the jobs nothing could know a subscriber from an
anonymous visitor, and so everybody was FIFO.

A ticket fixes that without giving the docking host a database or a copy of
the user table. The API, which does know the plan, signs a tiny assertion:

    band . expiry . audience      ->  HMAC-SHA256 with a shared secret

The browser passes it to the docking host with the job, and the host verifies
the signature and the expiry. Nothing identifying is in it. It says "whoever
holds this may use band 0 until 20:14", and nothing about who they are.

Three rules this holds to.

**It fails closed, to the honest default.** No secret configured, a bad
signature, a stale ticket or a malformed one all mean the free band. A
forged ticket cannot buy priority, and a misconfiguration degrades to the
behaviour the pricing page describes for a free account rather than giving
everyone priority.

**It is not authentication.** It grants a queue position and nothing else.
Rate limits, job caps and metering are all still enforced where they were:
per IP and per client id on the docking host, and against the account on the
API. A stolen ticket buys somebody a better place in a queue, which is worth
roughly nothing, which is exactly why this can be a stateless string instead
of a session.

**The secret is never in the repo.** DOCK_TICKET_SECRET is an environment
variable on both services. Without it on the API no ticket is issued; without
it on the docking host no ticket is accepted.
"""
import base64
import hashlib
import hmac
import os
import time

SECRET = os.environ.get('DOCK_TICKET_SECRET') or ''
TTL_SECONDS = int(os.environ.get('DOCK_TICKET_TTL', '900'))

# Must match docking.PRIORITY_*. Duplicated as plain ints rather than imported
# so this module works on a host that has no docking.py, and checked against
# docking's own constants by tests/test_consensus.py.
BAND_PAID = 0
BAND_FREE = 10
VALID_BANDS = (BAND_PAID, BAND_FREE)

AUDIENCE = 'dock'


def available():
    return bool(SECRET)


def _sign(payload):
    mac = hmac.new(SECRET.encode('utf-8'), payload.encode('utf-8'),
                   hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac).decode('ascii').rstrip('=')


def issue(band, now=None):
    """A ticket for `band`, or None when no secret is configured.

    Returns a string of the form "band.expiry.audience.signature". The parts
    are joined with dots and none of them may contain one, so the split on
    verification cannot be confused by a crafted value.
    """
    if not SECRET:
        return None
    if band not in VALID_BANDS:
        raise ValueError('unknown priority band %r' % (band,))
    exp = int((now or time.time()) + TTL_SECONDS)
    payload = '%d.%d.%s' % (band, exp, AUDIENCE)
    return '%s.%s' % (payload, _sign(payload))


def band_of(ticket, now=None):
    """The band a ticket grants, or BAND_FREE if it grants nothing.

    Never raises and never returns a band better than the ticket proves. Every
    failure, including no secret being configured at all, is the free band.
    """
    if not SECRET or not ticket or not isinstance(ticket, str):
        return BAND_FREE
    parts = ticket.split('.')
    if len(parts) != 4:
        return BAND_FREE
    band_s, exp_s, audience, sig = parts
    if audience != AUDIENCE:
        return BAND_FREE
    payload = '%s.%s.%s' % (band_s, exp_s, audience)
    # compare_digest, not ==, so a wrong signature cannot be found a byte at a
    # time by timing the comparison.
    if not hmac.compare_digest(sig, _sign(payload)):
        return BAND_FREE
    try:
        band, exp = int(band_s), int(exp_s)
    except (TypeError, ValueError):
        return BAND_FREE
    if band not in VALID_BANDS:
        return BAND_FREE
    if exp < (now or time.time()):
        return BAND_FREE
    return band
