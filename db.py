"""Tiny database layer: SQLite by default, Postgres when DATABASE_URL is set.

Render's free web services have an ephemeral filesystem, so the SQLite file is
wiped on every redeploy. Point DATABASE_URL at any Postgres instance (Render,
Neon, Supabase, ...) to make accounts and saved work persistent.
"""
import os
import sqlite3
import time

DATABASE_URL = os.environ.get('DATABASE_URL', '').strip()
if DATABASE_URL.startswith('postgres://'):
    DATABASE_URL = 'postgresql://' + DATABASE_URL[len('postgres://'):]

IS_POSTGRES = DATABASE_URL.startswith('postgresql://')
# Local dev only; production sets DATABASE_URL and uses Postgres. SB_SQLITE_PATH
# exists so a test can point at a scratch file: without it, running the schema
# or migration tests writes into the developer's own working database.
SQLITE_PATH = os.environ.get(
    'SB_SQLITE_PATH',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'smileberta.db'))

if IS_POSTGRES:
    try:
        import psycopg2
        import psycopg2.extras
    except ImportError:
        print('[db] psycopg2 not installed, falling back to SQLite')
        IS_POSTGRES = False


class DatabaseUnavailable(RuntimeError):
    """Raised when the database cannot be reached (mapped to HTTP 503 by the app)."""


def _pg_connect():
    """A fresh connection per request.

    Hosted Postgres (Neon, Supabase, Render) closes idle connections and may
    suspend when idle; pooled connections then fail at random. A new connection
    costs ~50 ms and is always healthy. One retry covers a cold-starting database.
    """
    last = None
    for attempt in range(3):
        try:
            return psycopg2.connect(DATABASE_URL, connect_timeout=15, keepalives=1,
                                    keepalives_idle=30, keepalives_interval=10, keepalives_count=3)
        except psycopg2.OperationalError as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise DatabaseUnavailable(str(last).split('\n')[0])


class _Conn:
    """Uniform wrapper so app code can use `?` placeholders and dict rows on both engines."""

    def __init__(self):
        if IS_POSTGRES:
            self._raw = _pg_connect()
        else:
            self._raw = sqlite3.connect(SQLITE_PATH, timeout=15)
            self._raw.row_factory = sqlite3.Row
            self._raw.execute('PRAGMA foreign_keys = ON')

    def _sql(self, sql):
        return sql.replace('?', '%s') if IS_POSTGRES else sql

    def execute(self, sql, params=()):
        if IS_POSTGRES:
            cur = self._raw.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute(self._sql(sql), params)
            return cur
        return self._raw.execute(sql, params)

    def insert(self, sql, params=()):
        """Run an INSERT and return the new row id."""
        if IS_POSTGRES:
            cur = self.execute(sql + ' RETURNING id', params)
            return cur.fetchone()['id']
        return self._raw.execute(sql, params).lastrowid

    def one(self, sql, params=()):
        row = self.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def all(self, sql, params=()):
        return [dict(r) for r in self.execute(sql, params).fetchall()]

    def commit(self):
        self._raw.commit()

    def close(self):
        try:
            if IS_POSTGRES:
                self._raw.rollback()
        except Exception:
            pass
        try:
            self._raw.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        self.close()


def is_integrity_error(exc):
    if isinstance(exc, sqlite3.IntegrityError):
        return True
    return IS_POSTGRES and type(exc).__name__ == 'IntegrityError'


_SCHEMA_SQLITE = '''
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tokens (
    token      TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS fragment_library (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    smiles     TEXT NOT NULL,
    img_data   TEXT,
    props      TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS items (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,
    name       TEXT NOT NULL,
    summary    TEXT,
    data       TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER REFERENCES users(id) ON DELETE SET NULL,
    client_id     TEXT,
    tool          TEXT NOT NULL,
    verdict       TEXT NOT NULL,
    input_smiles  TEXT,
    output_smiles TEXT,
    corrected     TEXT,
    target        TEXT,
    note          TEXT,
    meta          TEXT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_feedback_tool ON feedback(tool, created_at);
CREATE INDEX IF NOT EXISTS idx_items_user ON items(user_id, kind);
CREATE INDEX IF NOT EXISTS idx_tokens_user ON tokens(user_id);
CREATE TABLE IF NOT EXISTS bert_usage (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ident   TEXT NOT NULL,
    day     TEXT NOT NULL,
    turns   INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    in_tokens  INTEGER NOT NULL DEFAULT 0,
    out_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_bert_usage ON bert_usage(ident, day);
CREATE TABLE IF NOT EXISTS redock_cache (
    cache_key  TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
'''

_SCHEMA_PG = '''
CREATE TABLE IF NOT EXISTS users (
    id            SERIAL PRIMARY KEY,
    username      TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tokens (
    token      TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS fragment_library (
    id         SERIAL PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    smiles     TEXT NOT NULL,
    img_data   TEXT,
    props      TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS items (
    id         SERIAL PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,
    name       TEXT NOT NULL,
    summary    TEXT,
    data       TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS feedback (
    id            SERIAL PRIMARY KEY,
    user_id       INTEGER REFERENCES users(id) ON DELETE SET NULL,
    client_id     TEXT,
    tool          TEXT NOT NULL,
    verdict       TEXT NOT NULL,
    input_smiles  TEXT,
    output_smiles TEXT,
    corrected     TEXT,
    target        TEXT,
    note          TEXT,
    meta          TEXT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_feedback_tool ON feedback(tool, created_at);
CREATE INDEX IF NOT EXISTS idx_items_user ON items(user_id, kind);
CREATE INDEX IF NOT EXISTS idx_tokens_user ON tokens(user_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_lower ON users (lower(username));
CREATE TABLE IF NOT EXISTS bert_usage (
    id      SERIAL PRIMARY KEY,
    ident   TEXT NOT NULL,
    day     TEXT NOT NULL,
    turns   INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    in_tokens  INTEGER NOT NULL DEFAULT 0,
    out_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_bert_usage ON bert_usage(ident, day);
CREATE TABLE IF NOT EXISTS redock_cache (
    cache_key  TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
'''


_schema_ready = False
_schema_lock = __import__('threading').Lock()


def _create_schema():
    conn = _Conn()
    try:
        if IS_POSTGRES:
            for stmt in _SCHEMA_PG.split(';'):
                if stmt.strip():
                    conn.execute(stmt)
            # Opt-in consent to let saved feedback be used for retraining.
            # Defaults to 0: nobody is opted in without choosing to be.
            conn.execute('ALTER TABLE users ADD COLUMN IF NOT EXISTS train_consent INTEGER DEFAULT 0')
        else:
            conn._raw.executescript(_SCHEMA_SQLITE)
            # Older SQLite databases had a tokens table without created_at.
            cols = [r['name'] for r in conn.all('PRAGMA table_info(tokens)')]
            if 'created_at' not in cols:
                conn.execute('ALTER TABLE tokens ADD COLUMN created_at TIMESTAMP')
                conn.execute('UPDATE tokens SET created_at = CURRENT_TIMESTAMP')
            ucols = [r['name'] for r in conn.all('PRAGMA table_info(users)')]
            if 'train_consent' not in ucols:
                conn.execute('ALTER TABLE users ADD COLUMN train_consent INTEGER DEFAULT 0')
            try:
                conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_users_lower ON users (lower(username))')
            except sqlite3.IntegrityError:
                pass  # legacy local DB with case-duplicate usernames
        conn.commit()
    finally:
        conn.close()


def ensure_schema():
    """Create tables once. Retried on later requests if the database was unreachable at boot.

    When DATABASE_URL is set we never fall back to SQLite: silently switching to an
    ephemeral file is exactly what made accounts disappear.
    """
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if not _schema_ready:
            _create_schema()
            run_migrations()
            _schema_ready = True


# ── Migrations ──────────────────────────────────────────────────────────────
# The tables above are created with CREATE TABLE IF NOT EXISTS, which cannot
# express a change to a table that already exists. Anything after this point
# is a numbered file in migrations/, applied once and recorded, so a schema
# change ships with the code that needs it rather than being run by hand on a
# database nobody can see.
#
# A migration file may use {PK} for an auto-incrementing primary key, which is
# spelled differently in Postgres and SQLite.

MIGRATIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'migrations')


def _applied_migrations(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS schema_migrations ('
                 'name TEXT PRIMARY KEY, applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.commit()
    return {r['name'] for r in conn.all('SELECT name FROM schema_migrations')}


def pending_migrations(applied):
    if not os.path.isdir(MIGRATIONS_DIR):
        return []
    names = sorted(f for f in os.listdir(MIGRATIONS_DIR) if f.endswith('.sql'))
    return [n for n in names if n not in applied]


def run_migrations():
    """Apply every migration not yet recorded, in filename order."""
    conn = _Conn()
    try:
        applied = _applied_migrations(conn)
        todo = pending_migrations(applied)
        for name in todo:
            with open(os.path.join(MIGRATIONS_DIR, name), encoding='utf-8') as fh:
                sql = fh.read()
            sql = sql.replace('{PK}', 'SERIAL PRIMARY KEY' if IS_POSTGRES
                              else 'INTEGER PRIMARY KEY AUTOINCREMENT')
            # Comments come out BEFORE the split, not after. Splitting first
            # and stripping second means a semicolon inside a `--` comment
            # ends a statement: the text after it survives as a fragment with
            # no `--` of its own, gets executed, and the error names a word
            # from the prose. That cost half an hour on 0007, whose comment
            # said "lost in a spam folder; the row is the record".
            stripped = '\n'.join(l for l in sql.splitlines()
                                 if not l.strip().startswith('--'))
            for stmt in stripped.split(';'):
                if stmt.strip():
                    conn.execute(stmt)
            conn.execute('INSERT INTO schema_migrations (name) VALUES (?)', (name,))
            conn.commit()
            print('[db] applied migration %s' % name)
    finally:
        conn.close()


def connect():
    ensure_schema()
    return _Conn()


def init_db():
    try:
        ensure_schema()
    except DatabaseUnavailable as e:
        print('[db] Database not reachable yet, will retry on first request:', e)


# ── Bert usage ledger ───────────────────────────────────────────────────────
# The free allowance is what stops the Anthropic bill from being open-ended, so
# it lives in Postgres rather than in memory: a free-tier restart (which happens
# on every sleep) would otherwise hand everyone a fresh allowance.

def bert_usage(idents, day):
    """Today's turn count for each identity, highest first."""
    if not idents:
        return 0
    marks = ','.join('?' for _ in idents)
    with connect() as conn:
        rows = conn.all(f'SELECT ident, turns FROM bert_usage WHERE day = ? AND ident IN ({marks})',
                        (day, *idents))
    by_ident = {r['ident']: r['turns'] for r in rows}
    return max([by_ident.get(i, 0) for i in idents] or [0])


def bert_record(idents, day, tool_calls=0, in_tokens=0, out_tokens=0):
    """Count one finished turn against every identity it belongs to."""
    with connect() as conn:
        for ident in idents:
            updated = conn.execute(
                'UPDATE bert_usage SET turns = turns + 1, tool_calls = tool_calls + ?, '
                'in_tokens = in_tokens + ?, out_tokens = out_tokens + ?, updated_at = CURRENT_TIMESTAMP '
                'WHERE ident = ? AND day = ?',
                (tool_calls, in_tokens, out_tokens, ident, day)).rowcount
            if not updated:
                try:
                    conn.execute(
                        'INSERT INTO bert_usage (ident, day, turns, tool_calls, in_tokens, out_tokens) '
                        'VALUES (?, ?, 1, ?, ?, ?)', (ident, day, tool_calls, in_tokens, out_tokens))
                except Exception as e:
                    if not is_integrity_error(e):
                        raise
                    conn.execute(  # another worker inserted the row first
                        'UPDATE bert_usage SET turns = turns + 1, tool_calls = tool_calls + ?, '
                        'in_tokens = in_tokens + ?, out_tokens = out_tokens + ? WHERE ident = ? AND day = ?',
                        (tool_calls, in_tokens, out_tokens, ident, day))


# ── Redocking-validation cache ──────────────────────────────────────────────
# A validation of one PDB ID at given settings is the same run for everybody, so
# it is computed once and shared. The cache is also what lets a first-time
# visitor see a real number instead of waiting for Vina.

def bert_message_record(ident, day, model, **kw):
    """One row per Bert turn that reached the model. Never raises.

    Cost accounting must not be able to break a reply that already happened,
    so a failure here is swallowed by the caller.
    """
    with connect() as conn:
        conn.execute(
            'INSERT INTO bert_messages (ident, user_id, day, model, tier, large, byok, '
            'tool_calls, in_tokens, out_tokens, cache_write, cache_read, cost_usd, seconds) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (ident, kw.get('user_id'), day, model, kw.get('tier'),
             1 if kw.get('large') else 0, 1 if kw.get('byok') else 0,
             kw.get('tool_calls', 0), kw.get('in_tokens', 0), kw.get('out_tokens', 0),
             kw.get('cache_write', 0), kw.get('cache_read', 0),
             kw.get('cost_usd'), kw.get('seconds')))
        conn.commit()


def bert_cost_summary(days=30):
    """Totals, per-day and per-model cost, for /admin/costs."""
    with connect() as conn:
        overall = conn.one(
            'SELECT COUNT(*) AS messages, SUM(cost_usd) AS cost, '
            'SUM(in_tokens) AS in_tokens, SUM(out_tokens) AS out_tokens, '
            'SUM(cache_read) AS cache_read, SUM(cache_write) AS cache_write, '
            'SUM(tool_calls) AS tool_calls FROM bert_messages WHERE byok = 0')
        by_day = conn.all(
            'SELECT day, COUNT(*) AS messages, SUM(cost_usd) AS cost '
            'FROM bert_messages WHERE byok = 0 GROUP BY day ORDER BY day DESC LIMIT ?',
            (days,))
        by_model = conn.all(
            'SELECT model, COUNT(*) AS messages, SUM(cost_usd) AS cost, '
            'AVG(cost_usd) AS avg_cost FROM bert_messages WHERE byok = 0 '
            'GROUP BY model ORDER BY cost DESC')
        by_user = conn.all(
            'SELECT ident, COUNT(*) AS messages, SUM(cost_usd) AS cost '
            'FROM bert_messages WHERE byok = 0 GROUP BY ident '
            'ORDER BY cost DESC LIMIT 25')
        recent = conn.all(
            'SELECT model, tier, large, tool_calls, in_tokens, out_tokens, '
            'cache_read, cost_usd, seconds, created_at FROM bert_messages '
            'ORDER BY id DESC LIMIT 50')
    return {'overall': overall, 'by_day': by_day, 'by_model': by_model,
            'by_user': by_user, 'recent': recent}


def redock_cache_get(key):
    with connect() as conn:
        return conn.one('SELECT cache_key, payload, created_at FROM redock_cache WHERE cache_key = ?',
                        (key,))


def redock_cache_put(key, payload):
    with connect() as conn:
        updated = conn.execute('UPDATE redock_cache SET payload = ?, created_at = CURRENT_TIMESTAMP '
                               'WHERE cache_key = ?', (payload, key)).rowcount
        if not updated:
            try:
                conn.execute('INSERT INTO redock_cache (cache_key, payload) VALUES (?, ?)',
                             (key, payload))
            except Exception as e:
                if not is_integrity_error(e):
                    raise   # another worker inserted the same key first
