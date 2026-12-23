"""API keys: the thing that makes `api_calls_per_month` a real row.

The Researcher and Lab tiers have advertised 500 and 5,000 API calls a month
since the pricing page shipped. `entitlements.API_CALLS` existed as a resource
with a limit attached and nothing consumed it, because no route accepted a
key, so the row was struck through under "Planned, not included in this
price".

The design decision worth stating: a key authenticates as its owner on the
routes that already exist, rather than a parallel `/v1/` surface being built
beside them. Thirty tools do not need sixty routes, and two copies of a
handler drift the moment one is fixed. What a key changes is how the caller
proves who they are and that the call counts against the API allowance as
well as the tool's own.

Keys are stored as a SHA-256 hash and shown exactly once. If this table
leaked, nothing in it could be used to call the API. The UI has to be plain
that the value will not be shown again, because it cannot be.

No Flask here, so a test can import it.
"""
import hashlib
import secrets

PREFIX = 'sb_'
# Long enough that guessing is hopeless, short enough to paste into a header.
# 32 urlsafe characters is 192 bits of entropy.
KEY_BYTES = 24
DISPLAY_CHARS = 11            # "sb_" plus the first 8, enough to tell keys apart
MAX_KEYS_PER_USER = 10


class KeyError_(Exception):
    """Something the caller did wrong, with a message fit to show a user."""


def looks_like_key(token):
    """Cheap check before touching the database.

    Session tokens and API keys arrive in the same Authorization header, so
    something has to decide which table to look in. The prefix does it, and
    answering this wrong costs one wasted query, not a security hole: both
    paths still verify against their own table.
    """
    return bool(token) and isinstance(token, str) and token.startswith(PREFIX)


def _hash(key):
    return hashlib.sha256(key.encode('utf-8')).hexdigest()


def create(conn, user_id, name=None):
    """Mint a key. The plain value is returned once and never stored."""
    if not user_id:
        raise KeyError_('Sign in first.')
    live = conn.one('SELECT COUNT(*) AS n FROM api_keys WHERE user_id = ? '
                    'AND revoked_at IS NULL', (user_id,))['n']
    if live >= MAX_KEYS_PER_USER:
        raise KeyError_('You have %d active keys, which is the limit. Revoke '
                        'one before creating another.' % MAX_KEYS_PER_USER)
    key = PREFIX + secrets.token_urlsafe(KEY_BYTES)
    key_id = conn.insert(
        'INSERT INTO api_keys (user_id, name, prefix, key_hash) '
        'VALUES (?, ?, ?, ?)',
        (user_id, (name or '').strip()[:80] or None,
         key[:DISPLAY_CHARS], _hash(key)))
    conn.commit()
    return {'id': key_id, 'key': key, 'prefix': key[:DISPLAY_CHARS],
            'name': (name or '').strip()[:80] or None}


def listing(conn, user_id):
    """Every key this user has, revoked ones included, newest first.

    Revoked keys stay visible on purpose: "did I turn that one off" is a
    question people ask, and a disappeared row does not answer it.
    """
    rows = conn.all(
        'SELECT id, name, prefix, created_at, last_used_at, calls, revoked_at '
        'FROM api_keys WHERE user_id = ? ORDER BY id DESC', (user_id,))
    return [dict(r) for r in rows]


def revoke(conn, user_id, key_id):
    row = conn.one('SELECT * FROM api_keys WHERE id = ? AND user_id = ?',
                   (key_id, user_id))
    if not row:
        raise KeyError_('No such key.')
    if row['revoked_at']:
        raise KeyError_('That key is already revoked.')
    conn.execute('UPDATE api_keys SET revoked_at = CURRENT_TIMESTAMP WHERE id = ?',
                 (key_id,))
    conn.commit()


def resolve(conn, key):
    """The user a key belongs to, or None.

    Returns the same shape `current_user()` does, so a handler cannot tell the
    difference and nothing downstream needs a special case. A revoked key
    resolves to None, which is what makes revoking work.
    """
    if not looks_like_key(key):
        return None
    row = conn.one(
        'SELECT k.id AS api_key_id, u.id, u.username, u.created_at, '
        'u.train_consent FROM api_keys k JOIN users u ON u.id = k.user_id '
        'WHERE k.key_hash = ? AND k.revoked_at IS NULL', (_hash(key),))
    return dict(row) if row else None


def note_use(conn, api_key_id):
    """Record that a key was used. Never raises: it is bookkeeping.

    `calls` here is a convenience for the key list. The allowance is enforced
    against usage_events through entitlements, which is the single source of
    truth the brief insists on; this column is not read by any limit.
    """
    try:
        conn.execute('UPDATE api_keys SET last_used_at = CURRENT_TIMESTAMP, '
                     'calls = calls + 1 WHERE id = ?', (api_key_id,))
        conn.commit()
    except Exception:
        pass
