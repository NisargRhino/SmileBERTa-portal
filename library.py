"""Phase 8: conversation history, saved prompts, projects and storage.

Everything here is scoped to a user id that the route layer has already
authenticated. No function takes a username, so a bug in a route cannot turn
into one user reading another's conversations.
"""
import json
import re

import db
import entitlements
from config import pricing as PRICING

# Free-tier caps on things that are not metered per use but accumulate.
# They come from the tier definitions so there is one source of truth.
STARTER_PROMPTS = [
    ('Dock and profile',
     'Dock {ligand} into {pdb_id} and give me the ADMET profile of the best pose.'),
    ('Fragment a molecule',
     'Break {smiles} into fragments and tell me which ones look most promising.'),
    ('Check liabilities',
     'Run the liability filters on {smiles} and explain anything that fires.'),
    ('Find the structure',
     'Find the AlphaFold structure for {gene} and tell me how confident it is.'),
    ('Compare two molecules',
     'Compare {smiles_a} and {smiles_b} on drug-likeness, ADMET and synthetic accessibility.'),
    ('Literature check',
     'Find recent papers on {target} and summarise what is known about its binding site.'),
    ('Clean then classify',
     'Standardise {smiles}, then tell me what drug class it belongs to.'),
    ('Pharmacophore and pose',
     'Predict the pharmacophore for {smiles}, then dock it into {pdb_id} and tell me '
     'whether the predicted contacts actually formed.'),
    ('Find neighbours',
     'Find molecules similar to {smiles} and tell me what they are used for.'),
    ('Conformers for docking',
     'Generate conformers for {smiles} and dock the lowest-energy one into {pdb_id}.'),
]

VARIABLE_RE = re.compile(r'\{([a-zA-Z][a-zA-Z0-9_]*)\}')


class LibraryError(Exception):
    """Something the user can act on."""


# ── Conversations ───────────────────────────────────────────────────────────

def conversation_limit(plan):
    """How many conversations a plan keeps. None means unlimited."""
    tier = PRICING.TIERS.get(plan) or PRICING.TIERS['free']
    return tier.get('conversations')


class ConversationLocked(LibraryError):
    """An append to a conversation past the plan's cap."""


def locked_conversations(conn, user_id, plan):
    """Ids past the plan's cap, which the library shows as read-only.

    The ordering has to match list_conversations exactly, or the padlock in
    the UI and the refusal from the API would disagree about which
    conversation is which. Appending bumps updated_at, so without this check
    writing to a locked conversation would float it back to the top and the
    cap would mean nothing at all.
    """
    keep = conversation_limit(plan)
    if keep is None:
        return set()
    rows = conn.all('SELECT id FROM conversations WHERE user_id = ? '
                    'AND archived = 0 ORDER BY updated_at DESC', (user_id,))
    return {r['id'] for r in rows[keep:]}


def check_writable(conn, user_id, conv_id, plan):
    """Raise if this conversation is read-only on this plan.

    The pricing table sells a conversation count and the library tells the
    user older ones are read-only. Both are claims, so the server has to be
    the thing that enforces them.
    """
    if int(conv_id) in locked_conversations(conn, user_id, plan):
        keep = conversation_limit(plan)
        raise ConversationLocked(
            'The %s plan keeps %d conversations. This one is older than that, '
            'so it is read-only. Nothing has been deleted: rename or delete a '
            'newer conversation, or upgrade, to write here again.' % (plan, keep))


def list_conversations(conn, user_id, query=None, limit=100):
    sql = ('SELECT id, title, mode, message_n, project_id, created_at, updated_at '
           'FROM conversations WHERE user_id = ? AND archived = 0')
    args = [user_id]
    if query:
        # Search titles and message bodies, so "that EGFR run" finds it.
        sql += (' AND (title LIKE ? OR id IN (SELECT conversation_id FROM '
                'conversation_messages WHERE content LIKE ?))')
        like = '%' + str(query).strip() + '%'
        args += [like, like]
    sql += ' ORDER BY updated_at DESC LIMIT ?'
    args.append(int(limit))
    return conn.all(sql, tuple(args))


def create_conversation(conn, user_id, title=None, mode='auto', project_id=None):
    # insert() returns the new id on both engines. Reading back the newest row
    # instead would hand two simultaneous requests the same conversation.
    new_id = conn.insert(
        'INSERT INTO conversations (user_id, title, mode, project_id) VALUES (?, ?, ?, ?)',
        (user_id, (title or 'New conversation')[:200], mode, project_id))
    conn.commit()
    return new_id


def _own_conversation(conn, user_id, conv_id):
    row = conn.one(
        'SELECT id, title, mode, message_n, project_id, created_at, updated_at '
        'FROM conversations WHERE id = ? AND user_id = ?', (conv_id, user_id))
    if not row:
        raise LibraryError('That conversation does not exist.')
    return row


def get_conversation(conn, user_id, conv_id):
    meta = _own_conversation(conn, user_id, conv_id)
    messages = conn.all(
        'SELECT role, content, tool_calls, created_at FROM conversation_messages '
        'WHERE conversation_id = ? ORDER BY id', (conv_id,))
    for m in messages:
        if m.get('tool_calls'):
            try:
                m['tool_calls'] = json.loads(m['tool_calls'])
            except (TypeError, ValueError):
                m['tool_calls'] = []
        else:
            m['tool_calls'] = []
    meta['messages'] = messages
    return meta


def append_message(conn, user_id, conv_id, role, content, tool_calls=None):
    _own_conversation(conn, user_id, conv_id)
    conn.execute(
        'INSERT INTO conversation_messages (conversation_id, role, content, tool_calls) '
        'VALUES (?, ?, ?, ?)',
        (conv_id, role, content or '',
         json.dumps(tool_calls) if tool_calls else None))
    conn.execute(
        'UPDATE conversations SET message_n = message_n + 1, '
        'updated_at = CURRENT_TIMESTAMP WHERE id = ?', (conv_id,))
    conn.commit()


def rename_conversation(conn, user_id, conv_id, title):
    _own_conversation(conn, user_id, conv_id)
    name = (title or '').strip()[:200]
    if not name:
        raise LibraryError('Give the conversation a name.')
    conn.execute('UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP '
                 'WHERE id = ?', (name, conv_id))
    conn.commit()
    return name


def delete_conversation(conn, user_id, conv_id):
    _own_conversation(conn, user_id, conv_id)
    conn.execute('DELETE FROM conversation_messages WHERE conversation_id = ?', (conv_id,))
    conn.execute('DELETE FROM conversations WHERE id = ?', (conv_id,))
    conn.commit()


def export_markdown(conn, user_id, conv_id):
    """A conversation as Markdown, tool calls included."""
    conv = get_conversation(conn, user_id, conv_id)
    out = ['# %s' % conv['title'], '',
           '*Exported from SmileBERTa. %d message(s).*' % len(conv['messages']), '']
    for m in conv['messages']:
        who = 'You' if m['role'] == 'user' else 'Bert'
        out.append('## %s' % who)
        out.append('')
        if m['content']:
            out.append(m['content'])
            out.append('')
        for call in m['tool_calls'] or []:
            name = call.get('name') or call.get('tool') or 'tool'
            out.append('> **%s**' % name)
            args = call.get('args') or call.get('input')
            if args:
                out.append('>')
                out.append('> ```json')
                for line in json.dumps(args, indent=2).splitlines():
                    out.append('> ' + line)
                out.append('> ```')
            out.append('')
    return '\n'.join(out)


# ── Saved prompts ───────────────────────────────────────────────────────────

def prompt_variables(template):
    """The {names} in a template, in order, without duplicates."""
    seen, out = set(), []
    for name in VARIABLE_RE.findall(template or ''):
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def list_prompts(conn, user_id, org_id=None):
    sql = 'SELECT id, name, template, shared, uses, created_at FROM saved_prompts WHERE user_id = ?'
    args = [user_id]
    if org_id:
        sql += ' OR (org_id = ? AND shared = 1)'
        args.append(org_id)
    sql += ' ORDER BY created_at DESC'
    rows = conn.all(sql, tuple(args))
    for r in rows:
        r['variables'] = prompt_variables(r['template'])
    return rows


def create_prompt(conn, user_id, name, template, org_id=None, shared=False):
    name = (name or '').strip()[:120]
    template = (template or '').strip()
    if not name:
        raise LibraryError('Give the prompt a name.')
    if not template:
        raise LibraryError('A prompt needs some text.')
    conn.execute(
        'INSERT INTO saved_prompts (user_id, org_id, name, template, shared) '
        'VALUES (?, ?, ?, ?, ?)',
        (user_id, org_id, name, template, 1 if shared else 0))
    conn.commit()


def delete_prompt(conn, user_id, prompt_id):
    if not conn.one('SELECT id FROM saved_prompts WHERE id = ? AND user_id = ?',
                    (prompt_id, user_id)):
        raise LibraryError('That prompt does not exist.')
    conn.execute('DELETE FROM saved_prompts WHERE id = ?', (prompt_id,))
    conn.commit()


def fill_prompt(template, values):
    """Substitute {name} values, leaving unknown placeholders visible.

    A missing value is left as its placeholder rather than replaced with an
    empty string, so a half-filled prompt is obvious instead of silently
    asking Bert to dock nothing into nothing.
    """
    def repl(m):
        key = m.group(1)
        val = (values or {}).get(key)
        return str(val) if val not in (None, '') else m.group(0)
    return VARIABLE_RE.sub(repl, template or '')


# ── Projects ────────────────────────────────────────────────────────────────

def list_projects(conn, user_id, org_id=None):
    sql = 'SELECT id, name, description, shared, created_at FROM projects WHERE user_id = ?'
    args = [user_id]
    if org_id:
        sql += ' OR (org_id = ? AND shared = 1)'
        args.append(org_id)
    sql += ' ORDER BY created_at DESC'
    rows = conn.all(sql, tuple(args))
    for r in rows:
        r['items'] = (conn.one('SELECT COUNT(*) AS n FROM items WHERE project_id = ?',
                               (r['id'],)) or {}).get('n', 0)
        r['conversations'] = (conn.one('SELECT COUNT(*) AS n FROM conversations '
                                       'WHERE project_id = ?', (r['id'],)) or {}).get('n', 0)
    return rows


def create_project(conn, user_id, name, description=None, org_id=None, shared=False):
    name = (name or '').strip()[:120]
    if not name:
        raise LibraryError('Give the project a name.')
    conn.execute(
        'INSERT INTO projects (user_id, org_id, name, description, shared) '
        'VALUES (?, ?, ?, ?, ?)',
        (user_id, org_id, name, (description or '').strip()[:500], 1 if shared else 0))
    conn.commit()


def delete_project(conn, user_id, project_id):
    """Remove the grouping, never the work inside it."""
    if not conn.one('SELECT id FROM projects WHERE id = ? AND user_id = ?',
                    (project_id, user_id)):
        raise LibraryError('That project does not exist.')
    conn.execute('UPDATE items SET project_id = NULL WHERE project_id = ?', (project_id,))
    conn.execute('UPDATE conversations SET project_id = NULL WHERE project_id = ?', (project_id,))
    conn.execute('DELETE FROM projects WHERE id = ?', (project_id,))
    conn.commit()


def assign(conn, user_id, project_id, kind, item_id):
    """Put a saved item or a conversation into a project."""
    if project_id is not None:
        if not conn.one('SELECT id FROM projects WHERE id = ? AND user_id = ?',
                        (project_id, user_id)):
            raise LibraryError('That project does not exist.')
    table = {'item': 'items', 'conversation': 'conversations'}.get(kind)
    if not table:
        raise LibraryError('Unknown kind %r.' % kind)
    if not conn.one('SELECT id FROM %s WHERE id = ? AND user_id = ?' % table,
                    (item_id, user_id)):
        raise LibraryError('That item does not exist.')
    conn.execute('UPDATE %s SET project_id = ? WHERE id = ?' % table, (project_id, item_id))
    conn.commit()


# ── Storage ─────────────────────────────────────────────────────────────────

def storage_used(conn, user_id):
    """Bytes this user's saved artifacts occupy."""
    row = conn.one('SELECT COALESCE(SUM(bytes), 0) AS n FROM items WHERE user_id = ?',
                   (user_id,))
    return int((row or {}).get('n') or 0)


def storage_limit(plan):
    tier = PRICING.TIERS.get(plan) or PRICING.TIERS['free']
    mb = tier.get('storage_mb')
    return None if mb is None else int(mb) * 1024 * 1024


MAX_ITEMS_PER_USER = 1000


def save_run(conn, user_id, plan, kind, name, summary, data):
    """Save a tool run the user did not save by hand.

    This exists for the one gap the launch brief names outright: a docking
    job Bert ran was reported in the chat and then lost, because only the
    tool pages ever called POST /items. A dock is the most expensive thing on
    the platform and the most annoying to have to run a second time.

    It enforces what POST /items enforces, through the same accounting rather
    than a second copy of it: the per-user item ceiling and the plan's
    storage cap. Over either it saves nothing, touches nothing that already
    exists, and returns the reason, so the caller can say so. Failing quietly
    would make a lost run look like a saved one, which is the failure this is
    here to end.

    Returns (item_id, None) or (None, reason).
    """
    if not user_id:
        return None, 'not signed in'
    n = conn.one('SELECT COUNT(*) AS n FROM items WHERE user_id = ?', (user_id,))['n']
    if n >= MAX_ITEMS_PER_USER:
        return None, ('your workspace is full (%d items), so this run was not '
                      'saved' % MAX_ITEMS_PER_USER)
    blob = data if isinstance(data, str) else json.dumps(data or {})
    size = item_bytes(name, summary, blob)
    state = storage_state(conn, user_id, plan)
    if state['limit'] is not None and state['used'] + size > state['limit']:
        return None, ('this run was not saved: it would put you over your '
                      'storage limit')
    item_id = conn.insert(
        'INSERT INTO items (user_id, kind, name, summary, data, bytes) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        (user_id, kind, (name or 'Untitled')[:200], (summary or '')[:500], blob, size))
    conn.commit()
    return item_id, None


def storage_state(conn, user_id, plan):
    """Used, limit and what happens next.

    Over the cap, saved work is marked read-only rather than deleted. The
    brief is explicit that nothing is removed without warning, so this never
    deletes: it reports, and the UI and an email do the warning.
    """
    used = storage_used(conn, user_id)
    limit = storage_limit(plan)
    if limit is None:
        return {'used': used, 'limit': None, 'percent': 0, 'over': False,
                'remaining': None, 'plan': plan}
    pct = round(100.0 * used / limit, 1) if limit else 0.0
    return {
        'used': used,
        'limit': limit,
        'percent': min(pct, 999.0),
        'over': used > limit,
        'warn': pct >= 80,
        'remaining': max(0, limit - used),
        'plan': plan,
    }


def item_bytes(name, summary, data):
    """What one saved artifact costs in storage."""
    blob = data if isinstance(data, str) else json.dumps(data or {})
    return len((name or '').encode('utf-8')) \
        + len((summary or '').encode('utf-8')) \
        + len(blob.encode('utf-8'))


# ── Bert turn persistence helpers ───────────────────────────────────────────
# These parse what the SSE stream already sends the browser, so persistence
# cannot drift from what the user saw. They live here, not in app.py, so they
# are testable without importing Flask or PyTorch.

def title_from(text):
    """A conversation title from the first thing the user asked."""
    line = ' '.join(str(text or '').split())
    if len(line) <= 60:
        return line or 'New conversation'
    return line[:57].rsplit(' ', 1)[0] + '\u2026'


def collect_sse(chunk, text_parts, tool_calls):
    """Pull reply text and tool calls out of one SSE frame.

    A frame is 'event: NAME\ndata: JSON\n\n'. Anything unparseable is
    ignored rather than raised: a malformed frame must never cost somebody an
    answer they have already been billed for.
    """
    try:
        if not chunk.startswith('event: '):
            return
        head, _, rest = chunk.partition('\n')
        event = head[len('event: '):].strip()
        if event not in ('text', 'tool_start'):
            return
        line = rest.strip()
        if not line.startswith('data: '):
            return
        payload = json.loads(line[len('data: '):])
        if event == 'text':
            text_parts.append(payload.get('text', ''))
        else:
            tool_calls.append({'name': payload.get('name'),
                               'args': payload.get('input')})
    except Exception:                                 # noqa: BLE001
        pass
