"""The two emails the brief asks for, and the honest limits on both.

Phase 10.2: "If someone signs up and does not run anything in 24 hours, send
one short email with a link to a specific example."
Phase 9.3: "Email a nudge after 7 days of inactivity mid-course. One email,
with an unsubscribe."

Both are built here as pure selection logic plus a send, deliberately split
that way, because the hard part is not the message. It is these four rules:

**One email, ever, per person per reason.** A table records every send. A
re-run of the job finds nobody it has already written to, so a cron that
fires twice, or a deploy that re-runs it, cannot mail anybody twice. This is
the whole reason there is a table rather than a flag derived from timestamps.

**Never to somebody who did the thing.** Activation mail goes to accounts
that signed up and ran nothing. The moment they run something they stop
being selected, and if they run something between selection and sending they
are still not re-selected later because the send is recorded.

**Every email can be unsubscribed, and the link works without signing in.**
An unsubscribe that needs an account is not an unsubscribe. The token is
per-user and is checked against the database, so it cannot be guessed and
cannot be used to learn whether an address has an account.

**It needs something to run it.** There is no scheduler on this deployment.
`due_*` select, `send_*` send, and an admin route runs them, so the work is
testable and triggerable today; a cron or a scheduled job has to call it for
this to be automatic, and until something does, nothing is sent. Said plainly
rather than implied, because an email feature that silently never fires is
worse than none.

No Flask here: a test imports this.
"""
from datetime import datetime, timedelta

import db

ACTIVATION = 'activation'
COURSE_NUDGE = 'course_nudge'

# From the brief: 24 hours for activation, 7 days for a stalled course.
ACTIVATION_AFTER_HOURS = 24
NUDGE_AFTER_DAYS = 7

# Nobody is written to about something that happened a long time ago. A person
# who signed up three months ago and never came back is not activated by an
# email about it, and mail to a cold address is how a sending domain earns a
# spam reputation.
ACTIVATION_GIVE_UP_DAYS = 14
NUDGE_GIVE_UP_DAYS = 45


def _utcnow():
    return datetime.utcnow()


def already_sent(conn, user_id, kind):
    row = conn.one('SELECT 1 AS x FROM outreach_log WHERE user_id = ? AND kind = ?',
                   (user_id, kind))
    return bool(row)


def record(conn, user_id, kind, detail=None):
    """Write the send down before anything can go wrong with the next one."""
    conn.insert('INSERT INTO outreach_log (user_id, kind, detail) VALUES (?, ?, ?)',
                (user_id, kind, (detail or '')[:300] or None))
    conn.commit()


def unsubscribed(conn, user_id):
    row = conn.one('SELECT unsubscribed_at FROM users WHERE id = ?', (user_id,))
    return bool(row and row.get('unsubscribed_at'))


def unsubscribe(conn, token):
    """Turn off all outreach for whoever holds this token.

    Returns the username or None. The token is the unsubscribe capability, so
    it is compared against the stored value and nothing is revealed about an
    address that does not match.
    """
    if not token:
        return None
    row = conn.one('SELECT id, username FROM users WHERE unsubscribe_token = ?',
                   (str(token).strip(),))
    if not row:
        return None
    conn.execute('UPDATE users SET unsubscribed_at = CURRENT_TIMESTAMP WHERE id = ?',
                 (row['id'],))
    conn.commit()
    return row['username']


def token_for(conn, user_id):
    """This user's unsubscribe token, minted on first use."""
    row = conn.one('SELECT unsubscribe_token FROM users WHERE id = ?', (user_id,))
    if row and row.get('unsubscribe_token'):
        return row['unsubscribe_token']
    import secrets
    token = secrets.token_urlsafe(18)
    conn.execute('UPDATE users SET unsubscribe_token = ? WHERE id = ?',
                 (token, user_id))
    conn.commit()
    return token


def _ran_anything(conn, user_id):
    row = conn.one('SELECT 1 AS x FROM usage_events WHERE user_id = ? LIMIT 1',
                   (user_id,))
    if row:
        return True
    row = conn.one('SELECT 1 AS x FROM items WHERE user_id = ? LIMIT 1', (user_id,))
    return bool(row)


def due_activation(conn, now=None):
    """Accounts that signed up, ran nothing, and have not been written to.

    An address is required: usernames on this platform are often not email
    addresses, and there is nowhere to send to without one.
    """
    now = now or _utcnow()
    oldest = now - timedelta(days=ACTIVATION_GIVE_UP_DAYS)
    newest = now - timedelta(hours=ACTIVATION_AFTER_HOURS)
    rows = conn.all(
        'SELECT id, username FROM users '
        'WHERE created_at <= ? AND created_at >= ? AND unsubscribed_at IS NULL',
        (newest, oldest))
    out = []
    for r in rows or ():
        if '@' not in (r['username'] or ''):
            continue
        if already_sent(conn, r['id'], ACTIVATION):
            continue
        if _ran_anything(conn, r['id']):
            continue
        out.append(dict(r))
    return out


def due_course_nudge(conn, now=None):
    """Students who started a course, stalled, and have not been nudged.

    "Started and stalled" is the whole point: somebody who never opened a
    course does not want mail about one, and somebody who finished does not
    need a nudge.
    """
    now = now or _utcnow()
    stale = now - timedelta(days=NUDGE_AFTER_DAYS)
    oldest = now - timedelta(days=NUDGE_GIVE_UP_DAYS)
    # academy_progress, one row per user per unit, with updated_at moved every
    # time an attempt is recorded. There is no attempts table: the brief
    # allows retakes, so progress is idempotent per unit rather than a growing
    # log, and the most recent updated_at across a course is the last time the
    # student was seen in it.
    rows = conn.all(
        'SELECT user_id, course, MAX(updated_at) AS last_seen, '
        'SUM(attempts) AS attempts, SUM(completed) AS done, COUNT(*) AS units '
        'FROM academy_progress GROUP BY user_id, course')
    out = []
    for r in rows or ():
        last = r['last_seen']
        if isinstance(last, str):
            try:
                last = datetime.fromisoformat(last.replace('Z', ''))
            except ValueError:
                continue
        if last is None or last > stale or last < oldest:
            continue
        # Somebody who finished the course does not need a nudge about it.
        if r.get('units') and (r.get('done') or 0) >= r['units']:
            continue
        user = conn.one('SELECT id, username, unsubscribed_at FROM users WHERE id = ?',
                        (r['user_id'],))
        if not user or user.get('unsubscribed_at'):
            continue
        if '@' not in (user['username'] or ''):
            continue
        if already_sent(conn, user['id'], COURSE_NUDGE):
            continue
        out.append({'id': user['id'], 'username': user['username'],
                    'course': r['course'], 'last_seen': str(r['last_seen'])})
    return out


# ── Messages ────────────────────────────────────────────────────────────────
# Short, one link, and one thing to do. A long email about everything the
# platform can do is the email nobody reads.

def activation_message(site_url, unsubscribe_url):
    return (
        'Subject: Dock your first molecule in two minutes',
        'You made a SmileBERTa account and have not run anything yet, so here is '
        'the shortest possible first result.\n\n'
        'Dock benzamidine into trypsin:\n'
        '%s/docking?pdb=3PTB&ligand=NC%%28%%3DN%%29c1ccccc1\n\n'
        'The receptor and the box are filled in. Press Run. It takes about ten '
        'seconds and the pose lands in your workspace.\n\n'
        'If you would rather not hear from us again: %s\n'
        % (site_url.rstrip('/'), unsubscribe_url))


def nudge_message(site_url, course, unsubscribe_url):
    return (
        'Subject: Your SmileBERTa course is waiting',
        'You started a course on SmileBERTa and have not been back in a week.\n\n'
        'Pick up where you left off:\n%s/academy\n\n'
        'This is the only reminder we will send about it.\n\n'
        'If you would rather not hear from us again: %s\n'
        % (site_url.rstrip('/'), unsubscribe_url))


def run(conn, send, site_url, dry_run=False, now=None):
    """Select and send both kinds. `send(to, subject, body) -> bool`.

    The send is injected so a test never sends anything and the caller owns
    the SMTP configuration. `dry_run` reports who would be written to and
    records nothing, which is how you check the selection before trusting it.

    The send is recorded whether or not the mail server accepted it. That is
    deliberate: a provider that accepted and then bounced, or a transient
    failure, must not turn into a second attempt on the next run. One email,
    ever, is the rule, and erring towards not sending is the right direction
    for an address that may not want to hear from us at all.
    """
    sent = {'activation': [], 'course_nudge': [], 'dry_run': bool(dry_run)}
    for u in due_activation(conn, now=now):
        if dry_run:
            sent['activation'].append(u['username'])
            continue
        token = token_for(conn, u['id'])
        unsub = '%s/unsubscribe?t=%s' % (site_url.rstrip('/'), token)
        subject, bodytext = activation_message(site_url, unsub)
        send(u['username'], subject.replace('Subject: ', ''), bodytext)
        record(conn, u['id'], ACTIVATION)
        sent['activation'].append(u['username'])
    for u in due_course_nudge(conn, now=now):
        if dry_run:
            sent['course_nudge'].append(u['username'])
            continue
        token = token_for(conn, u['id'])
        unsub = '%s/unsubscribe?t=%s' % (site_url.rstrip('/'), token)
        subject, bodytext = nudge_message(site_url, u['course'], unsub)
        send(u['username'], subject.replace('Subject: ', ''), bodytext)
        record(conn, u['id'], COURSE_NUDGE)
        sent['course_nudge'].append(u['username'])
    return sent
