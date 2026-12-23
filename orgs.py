"""Organisations: seats, invites, membership and the instructor view.

The Lab tier has advertised ten seats since the pricing page shipped, and
`seats` sat in `pricing.UNBUILT` because nothing could create an
organisation or invite anyone to one. The tables have existed since
migration 0003 and `entitlements.subscription_for` has always pooled a
member's limits onto their organisation's subscription; what was missing was
every way of getting a row into them.

Three rules this module holds to.

**The organisation owns the subscription, the owner does not.** A Lab
subscription is moved onto the org row when the org is created, so every
member resolves to the same plan and the same billing period through the
path entitlements already used. Nothing in entitlements changed for this.

**A seat is counted when it is offered, not when it is taken.** Members plus
unaccepted invites must fit the plan's seat count. Counting only accepted
members would let an owner send fifty invites against ten seats and leave
the fortieth person to discover the limit after signing up, which is the
worst possible moment to find out.

**Removing a member never deletes their work.** It ends the pooling, so they
fall back to whatever subscription they hold themselves, usually free. Their
saved items, conversations and Academy progress are their own and are
untouched, the same way deleting a project unlinks its contents in
library.py rather than destroying them.

No Flask, no PyTorch: a test can import this.
"""
import secrets

import db
import entitlements
from config import pricing as PRICING

OWNER = 'owner'
MEMBER = 'member'


class OrgError(Exception):
    """Something the caller did wrong, with a message fit to show a user."""


# ── Reading ─────────────────────────────────────────────────────────────────

def org_for_user(conn, user_id):
    """The organisation this user belongs to, with their role, or None."""
    if not user_id:
        return None
    row = conn.one(
        'SELECT o.*, m.role AS member_role FROM org_members m '
        'JOIN orgs o ON o.id = m.org_id WHERE m.user_id = ? LIMIT 1', (user_id,))
    return dict(row) if row else None


def seat_limit(plan):
    """Seats the plan grants. None means the plan has no seat concept."""
    tier = PRICING.TIERS.get(plan) or PRICING.TIERS['free']
    return tier.get('seats')


def members(conn, org_id):
    return [dict(r) for r in conn.all(
        'SELECT m.user_id, m.role, m.created_at, u.username '
        'FROM org_members m JOIN users u ON u.id = m.user_id '
        'WHERE m.org_id = ? ORDER BY m.id', (org_id,))]


def pending_invites(conn, org_id):
    return [dict(r) for r in conn.all(
        'SELECT id, email, token AS code, created_at FROM org_invites '
        'WHERE org_id = ? AND accepted_by IS NULL AND revoked_at IS NULL '
        'ORDER BY id DESC', (org_id,))]


def seats_in_use(conn, org_id):
    """Accepted members plus invites still outstanding.

    Both, deliberately. See the module docstring: an invite that has not been
    accepted is a seat already promised to somebody.
    """
    m = conn.one('SELECT COUNT(*) AS n FROM org_members WHERE org_id = ?',
                 (org_id,))['n']
    i = conn.one('SELECT COUNT(*) AS n FROM org_invites WHERE org_id = ? '
                 'AND accepted_by IS NULL AND revoked_at IS NULL',
                 (org_id,))['n']
    return int(m) + int(i)


def state(conn, user_id, plan):
    """Everything the org page needs, for a member or an owner."""
    org = org_for_user(conn, user_id)
    if not org:
        return {
            'org': None,
            'can_create': (seat_limit(plan) or 1) > 1,
            'plan': plan,
            'seats': seat_limit(plan),
            'why': (None if (seat_limit(plan) or 1) > 1 else
                    'Your plan is for one person. The Lab plan includes seats '
                    'you can invite people to.'),
        }
    is_owner = org.get('member_role') == OWNER
    used = seats_in_use(conn, org['id'])
    return {
        'org': {'id': org['id'], 'name': org['name'], 'seats': org['seats'],
                'role': org.get('member_role')},
        'seats': org['seats'],
        'seats_used': used,
        'seats_left': max(0, int(org['seats']) - used),
        'members': members(conn, org['id']),
        # Only the owner is shown the invite codes: they are the capability to
        # join, so handing them to every member would let any member recruit.
        'invites': pending_invites(conn, org['id']) if is_owner else [],
        'plan': plan,
        'is_owner': is_owner,
    }


# ── Writing ─────────────────────────────────────────────────────────────────

def create_org(conn, user_id, name, plan):
    """Start an organisation and move the plan's subscription onto it.

    Refused unless the plan actually has more than one seat, because an
    organisation of one is a worse version of an ordinary account: it adds a
    pooling indirection and takes nothing away.
    """
    if not user_id:
        raise OrgError('Sign in first.')
    seats = seat_limit(plan) or 1
    if seats <= 1:
        raise OrgError('Your plan is for one person. The Lab plan includes '
                       'seats you can invite people to.')
    if org_for_user(conn, user_id):
        raise OrgError('You are already in an organisation.')
    name = (name or '').strip()[:120]
    if not name:
        raise OrgError('Give the organisation a name.')

    org_id = conn.insert(
        'INSERT INTO orgs (name, owner_id, seats) VALUES (?, ?, ?)',
        (name, user_id, seats))
    conn.execute('INSERT INTO org_members (org_id, user_id, role) VALUES (?, ?, ?)',
                 (org_id, user_id, OWNER))
    # The subscription moves to the org so every member resolves to it
    # through the path entitlements.subscription_for already took. The
    # user_id stays on the row: it is who pays, and the billing webhook
    # looks the row up by provider ids, not by this column.
    conn.execute(
        'UPDATE subscriptions SET org_id = ?, updated_at = CURRENT_TIMESTAMP '
        'WHERE user_id = ? AND plan = ? AND org_id IS NULL',
        (org_id, user_id, plan))
    conn.commit()
    entitlements.invalidate_all()
    return org_id


def invite(conn, org_id, inviting_user_id, email):
    """Offer a seat. Returns the invite row, whose token is the capability.

    The email is required: it is NOT NULL on the table from 0004, and it is
    also the only thing that tells an owner who a pending invite was for.
    A list of anonymous codes would be unmanageable the moment there is more
    than one outstanding.
    """
    org = conn.one('SELECT * FROM orgs WHERE id = ?', (org_id,))
    if not org:
        raise OrgError('No such organisation.')
    role = conn.one('SELECT role FROM org_members WHERE org_id = ? AND user_id = ?',
                    (org_id, inviting_user_id))
    if not role or role['role'] != OWNER:
        raise OrgError('Only the organisation owner can invite people.')
    used = seats_in_use(conn, org_id)
    if used >= int(org['seats']):
        raise OrgError(
            'All %d seats are taken or already offered. Remove a member, or '
            'revoke an invite nobody accepted, to free one up.' % int(org['seats']))

    email = (email or '').strip().lower()[:200]
    if not email or '@' not in email:
        raise OrgError('Give the email address of the person you are inviting.')
    if conn.one(
            'SELECT id FROM org_invites WHERE org_id = ? AND email = ? '
            'AND accepted_by IS NULL AND revoked_at IS NULL', (org_id, email)):
        raise OrgError('That address already has an invite waiting.')

    code = secrets.token_urlsafe(18)
    invite_id = conn.insert(
        'INSERT INTO org_invites (org_id, email, token, invited_by) '
        'VALUES (?, ?, ?, ?)', (org_id, email, code, inviting_user_id))
    conn.commit()
    return {'id': invite_id, 'code': code, 'email': email, 'org_id': org_id}


def revoke_invite(conn, org_id, owner_id, invite_id):
    role = conn.one('SELECT role FROM org_members WHERE org_id = ? AND user_id = ?',
                    (org_id, owner_id))
    if not role or role['role'] != OWNER:
        raise OrgError('Only the organisation owner can revoke an invite.')
    row = conn.one('SELECT * FROM org_invites WHERE id = ? AND org_id = ?',
                   (invite_id, org_id))
    if not row:
        raise OrgError('No such invite.')
    if row['accepted_by']:
        raise OrgError('That invite has already been accepted. Remove the '
                       'member instead.')
    conn.execute('UPDATE org_invites SET revoked_at = CURRENT_TIMESTAMP WHERE id = ?',
                 (invite_id,))
    conn.commit()


def accept(conn, user_id, code):
    """Join an organisation with an invite code."""
    if not user_id:
        raise OrgError('Sign in or create an account first, then open the '
                       'invite link again.')
    row = conn.one('SELECT * FROM org_invites WHERE token = ?', ((code or '').strip(),))
    if not row:
        raise OrgError('That invite link is not valid.')
    if row['revoked_at']:
        raise OrgError('That invite was withdrawn.')
    if row['accepted_by']:
        raise OrgError('That invite has already been used.')
    existing = org_for_user(conn, user_id)
    if existing:
        if existing['id'] == row['org_id']:
            raise OrgError('You are already a member of this organisation.')
        raise OrgError('You are already in another organisation. Leave it '
                       'first.')

    org = conn.one('SELECT * FROM orgs WHERE id = ?', (row['org_id'],))
    if not org:
        raise OrgError('That organisation no longer exists.')
    # Re-checked here, not only at invite time: seats can be filled between
    # the invite being sent and the link being opened.
    if seats_in_use(conn, org['id']) > int(org['seats']):
        raise OrgError('That organisation has no seats left. Ask the owner.')

    conn.execute('INSERT INTO org_members (org_id, user_id, role) VALUES (?, ?, ?)',
                 (org['id'], user_id, MEMBER))
    conn.execute('UPDATE org_invites SET accepted_by = ?, accepted_at = '
                 'CURRENT_TIMESTAMP WHERE id = ?', (user_id, row['id']))
    conn.commit()
    entitlements.invalidate_all()
    return {'org_id': org['id'], 'name': org['name']}


def remove_member(conn, org_id, acting_user_id, target_user_id):
    """Take a seat back. Never touches the member's saved work."""
    role = conn.one('SELECT role FROM org_members WHERE org_id = ? AND user_id = ?',
                    (org_id, acting_user_id))
    if not role:
        raise OrgError('You are not in that organisation.')
    leaving_self = int(acting_user_id) == int(target_user_id)
    if role['role'] != OWNER and not leaving_self:
        raise OrgError('Only the organisation owner can remove someone else.')
    target = conn.one('SELECT role FROM org_members WHERE org_id = ? AND user_id = ?',
                      (org_id, target_user_id))
    if not target:
        raise OrgError('They are not a member.')
    if target['role'] == OWNER:
        raise OrgError('The owner cannot be removed. Cancel the subscription '
                       'instead, or transfer ownership first.')
    conn.execute('DELETE FROM org_members WHERE org_id = ? AND user_id = ?',
                 (org_id, target_user_id))
    conn.commit()
    entitlements.invalidate_all()


# ── Instructor view (Phase 9.6) ─────────────────────────────────────────────

def progress_report(conn, org_id, owner_id, academy_module):
    """Per-seat Academy progress, for a Lab owner teaching a class.

    The brief calls this the hook for a teaching lab buying ten seats, so it
    answers the question an instructor actually has: who has finished what.
    It reports units completed and certificates earned, and deliberately not
    individual quiz answers or scores. An instructor needs to see who is
    stuck; reading a student's answers is a different and much larger
    promise about what this platform does with their work.
    """
    role = conn.one('SELECT role FROM org_members WHERE org_id = ? AND user_id = ?',
                    (org_id, owner_id))
    if not role or role['role'] != OWNER:
        raise OrgError('Only the organisation owner can see progress.')

    courses = academy_module.load_all()
    rows = []
    for m in members(conn, org_id):
        per_course = {}
        done_total = 0
        for c in courses:
            p = academy_module.course_progress(conn, m['user_id'], c)
            # `c['units']` on a loaded course is the list of units, not a
            # count: the count only appears under that name on the public
            # payload. Summing it gave "int + list".
            per_course[c['slug']] = {'completed': p.get('completed', 0),
                                     'total': p.get('total', len(c['units'])),
                                     'percent': p.get('percent', 0),
                                     'finished': bool(p.get('finished'))}
            done_total += p.get('completed', 0)
        certs = academy_module.certificates(conn, m['user_id'])
        rows.append({
            'user_id': m['user_id'],
            'username': m['username'],
            'role': m['role'],
            'joined': m['created_at'],
            'units_completed': done_total,
            'certificates': [c['course'] for c in certs],
            'courses': per_course,
            # Said plainly so nobody reads a zero as "did nothing": a member
            # who has not started is indistinguishable from one who never
            # signed in, and that distinction is not recorded anywhere.
        })
    total_units = sum(len(c['units']) for c in courses)
    return {
        'org_id': org_id,
        'courses': [{'slug': c['slug'], 'title': c['title'], 'units': len(c['units'])}
                    for c in courses],
        'total_units': total_units,
        'members': rows,
        'basis': 'Units completed and certificates earned. Individual answers '
                 'and scores are not shown: you can see who is stuck, not '
                 'what they wrote.',
    }
