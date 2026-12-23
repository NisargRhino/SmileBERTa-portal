/* Your lab: seats, invites, members and the instructor view.
   The Lab tier advertised ten seats from the day the pricing page shipped and
   nothing could create an organisation. This is the page that makes the row
   true, so `seats` could come out of pricing.UNBUILT. */
(function () {
  const { $, $$, api, auth, esc, icon, toast, modal, copy } = SB;
  let state = null;

  const show = (id, on) => $(id).classList.toggle('hidden', !on);

  // An invite link arriving as ?invite=CODE. The login page sends people here
  // with it once they have an account, because accepting needs one.
  function inviteFromUrl() {
    const p = new URLSearchParams(location.search);
    return (p.get('invite') || '').trim();
  }

  async function load() {
    if (!auth.loggedIn()) {
      show('#og-signin', true);
      const code = inviteFromUrl();
      if (code) {
        $('#og-signin').innerHTML =
          '<b>You have been invited to a lab.</b> '
          + `<a href="${esc(auth.loginUrl())}">Sign in or create an account</a>`
          + ', then open the invite link again to take your seat.';
      }
      return;
    }
    try { state = await api('/org'); }
    catch (e) { toast(e.message, 'error'); return; }

    const code = inviteFromUrl();
    if (code && !state.org) { await acceptInvite(code); return; }
    if (code && state.org) {
      $('#og-pending').innerHTML =
        '<b>You are already in an organisation.</b> An invite link only works for an '
        + 'account that is not in one yet.';
      show('#og-pending', true);
    }
    render();
  }

  async function acceptInvite(code) {
    try {
      const d = await api('/org/invites/accept', { method: 'POST', body: { code } });
      state = d;
      toast('You have joined ' + (d.joined ? d.joined.name : 'the organisation'), 'ok');
      // Limits now resolve to the organisation's plan, so the nav's usage
      // meter and every tool page cap are stale until this reloads.
      history.replaceState(null, '', 'org');
      render();
      SB.renderNav && SB.renderNav.refresh && SB.renderNav.refresh();
    } catch (e) {
      $('#og-pending').innerHTML = `<b>That invite could not be used.</b> ${esc(e.message)}`;
      $('#og-pending').classList.add('err');
      show('#og-pending', true);
      render();
    }
  }

  function render() {
    if (!state.org) {
      show('#og-none', true);
      show('#og-main', false);
      $('#og-none-why').textContent = state.why
        || 'Create an organisation to invite your group and share one plan.';
      show('#og-create', !!state.can_create);
      show('#og-upgrade', !state.can_create);
      return;
    }
    show('#og-none', false);
    show('#og-main', true);

    const o = state.org;
    $('#og-title').textContent = o.name;
    $('#og-seat-text').textContent =
      `${state.seats_used} of ${state.seats} seats used · ${state.seats_left} left`;
    const pct = state.seats ? Math.round(state.seats_used / state.seats * 100) : 0;
    $('#og-seatbar').classList.toggle('full', state.seats_left === 0);
    $('#og-seatbar').querySelector('i').style.width = Math.min(100, pct) + '%';

    renderMembers();
    show('#og-invite-panel', !!state.is_owner);
    if (state.is_owner) {
      renderInvites();
      loadProgress();
    }
  }

  function renderMembers() {
    const me = auth.username();
    $('#og-member-count').textContent = `${(state.members || []).length} in the lab`;
    $('#og-members').innerHTML = (state.members || []).map((m) => `
      <div class="og-row">
        <div>
          <div class="t">${esc(m.username)}${m.username === me ? ' <span class="badge cyan">you</span>' : ''}
            ${m.role === 'owner' ? '<span class="badge violet">owner</span>' : ''}</div>
          <div class="m">Joined ${esc(fmtDate(m.created_at))}</div>
        </div>
        <div>${m.role === 'owner' ? ''
          : (state.is_owner || m.username === me
            ? `<button class="btn btn-xs btn-ghost" data-remove="${m.user_id}">${
                m.username === me ? 'Leave' : 'Remove'}</button>`
            : '')}</div>
      </div>`).join('') || '<p class="muted" style="font-size:.86rem;margin:0">Nobody yet.</p>';

    $$('[data-remove]').forEach((b) => b.addEventListener('click', async () => {
      const id = +b.dataset.remove;
      const m = state.members.find((x) => x.user_id === id);
      const self = m.username === auth.username();
      const ok = await modal({
        title: self ? 'Leave this lab?' : 'Remove ' + m.username + '?',
        body: `<p class="text-2">${self
          ? 'You will go back to your own plan, usually Free.'
          : esc(m.username) + ' will go back to their own plan, usually Free.'}
          Nothing they have saved is deleted: their molecules, runs, conversations and
          Academy progress stay theirs.</p>`,
        actions: [{ label: 'Cancel', value: false },
                  { label: self ? 'Leave' : 'Remove', danger: true, value: true }],
      });
      if (!ok) return;
      try {
        state = await api(`/org/members/${id}/remove`, { method: 'POST', body: {} });
        toast(self ? 'You have left the lab' : 'Removed', 'ok');
        if (self) { location.href = 'org'; return; }
        render();
      } catch (e) { toast(e.message, 'error'); }
    }));
  }

  function inviteLink(code) {
    return location.origin + location.pathname.replace(/[^/]*$/, '') + 'org?invite=' + code;
  }

  function renderInvites() {
    const list = state.invites || [];
    if (!list.length) {
      $('#og-invites').innerHTML =
        '<p class="muted" style="font-size:.82rem;margin:0">No invites waiting.</p>';
      return;
    }
    $('#og-invites').innerHTML = list.map((i) => `
      <div class="og-row" style="display:block">
        <div class="row" style="justify-content:space-between;gap:10px;align-items:flex-start">
          <div><div class="t">${esc(i.email || 'Unnamed invite')}</div>
            <div class="m">Offered ${esc(fmtDate(i.created_at))} · seat held until accepted</div></div>
          <div style="display:flex;gap:6px">
            <button class="btn btn-xs" data-copy="${esc(i.code)}">Copy link</button>
            <button class="btn btn-xs btn-ghost" data-revoke="${i.id}">Revoke</button>
          </div>
        </div>
        <div class="invite-link">${esc(inviteLink(i.code))}</div>
      </div>`).join('');

    $$('[data-copy]').forEach((b) => b.addEventListener('click', () => {
      copy(inviteLink(b.dataset.copy));
      toast('Invite link copied', 'ok');
    }));
    $$('[data-revoke]').forEach((b) => b.addEventListener('click', async () => {
      const ok = await modal({
        title: 'Revoke this invite?',
        body: '<p class="text-2">The link stops working and the seat comes back. '
            + 'If they have already used it they are a member, and you remove them '
            + 'instead.</p>',
        actions: [{ label: 'Cancel', value: false },
                  { label: 'Revoke', danger: true, value: true }],
      });
      if (!ok) return;
      try {
        state = await api(`/org/invites/${b.dataset.revoke}/revoke`, { method: 'POST', body: {} });
        toast('Invite revoked', 'ok');
        render();
      } catch (e) { toast(e.message, 'error'); }
    }));
  }

  async function loadProgress() {
    show('#og-progress-panel', true);
    let d;
    try { d = await api('/org/progress'); }
    catch (e) {
      $('#og-progress').innerHTML = `<p class="muted" style="font-size:.85rem;margin:0">${esc(e.message)}</p>`;
      return;
    }
    $('#og-progress-note').textContent =
      `${d.members.length} members · ${d.total_units} units across ${d.courses.length} courses`;

    const head = d.courses.map((c) => `<th>${esc(c.title)}</th>`).join('');
    const rows = d.members.map((m) => {
      const cells = d.courses.map((c) => {
        const p = m.courses[c.slug] || { completed: 0, total: c.units, percent: 0 };
        return `<td><span class="prog-cell${p.finished ? ' done' : ''}">
          <span class="bar"><i style="width:${Math.min(100, p.percent)}%"></i></span>
          <span class="mono" style="font-size:.76rem">${p.completed}/${p.total}</span>
        </span></td>`;
      }).join('');
      return `<tr><td><b style="color:#fff">${esc(m.username)}</b>${
        m.role === 'owner' ? ' <span class="badge violet">owner</span>' : ''}</td>
        ${cells}
        <td class="num">${m.certificates.length || ''}</td></tr>`;
    }).join('');

    $('#og-progress').innerHTML = `
      <div class="table-wrap"><table class="table prog-table"><thead><tr>
        <th>Member</th>${head}<th class="num">Certificates</th>
      </tr></thead><tbody>${rows}</tbody></table></div>
      <p class="muted" style="font-size:.78rem;margin:12px 0 0;line-height:1.6">${esc(d.basis)}
        A member who has not started looks the same as one who has never signed in:
        that difference is not recorded anywhere.</p>`;
  }

  function fmtDate(iso) {
    if (!iso) return '–';
    const s = String(iso).replace(' ', 'T') + (/[Z+]/.test(iso) ? '' : 'Z');
    const d = new Date(s);
    return isNaN(d) ? String(iso) : d.toLocaleDateString();
  }

  $('#og-create-btn').addEventListener('click', async () => {
    const name = $('#og-name').value.trim();
    if (!name) { toast('Give the organisation a name'); return; }
    try {
      state = await api('/org', { method: 'POST', body: { name } });
      toast('Organisation created', 'ok');
      render();
    } catch (e) { toast(e.message, 'error'); }
  });

  $('#og-invite-btn').addEventListener('click', async () => {
    const email = $('#og-email').value.trim();
    if (!email) { toast('Enter their email address'); return; }
    const btn = $('#og-invite-btn');
    btn.disabled = true;
    try {
      const d = await api('/org/invites', { method: 'POST', body: { email } });
      state = d;
      $('#og-email').value = '';
      toast(d.emailed ? 'Invite sent' : 'Invite created: copy the link below to send it', 'ok');
      render();
    } catch (e) { toast(e.message, 'error'); }
    finally { btn.disabled = false; }
  });

  load();
}());
