/* Admin dashboard (visible only to usernames listed in ADMIN_USERNAMES on the API). */
(function () {
  const { $, $$, api, auth, esc, icon, toast, modal } = SB;
  let data = null;
  const fmtDate = (iso) => (iso ? new Date(String(iso).replace(' ', 'T') + (/[Z+]/.test(iso) ? '' : 'Z')).toLocaleString() : '–');
  const fmtUp = (s) => (s > 3600 ? Math.floor(s / 3600) + 'h ' : '') + Math.floor((s % 3600) / 60) + 'm';

  function gate(msg) { $('#gate').classList.remove('hidden'); $('#admin').classList.add('hidden'); if (msg) $('#gate-msg').textContent = msg; }

  async function load() {
    if (!auth.loggedIn()) return gate('Sign in with the admin account to view this page.');
    try { data = await api('/admin/overview'); }
    catch (e) { return gate(/admin/i.test(e.message) ? 'This account does not have admin access.' : e.message); }
    $('#gate').classList.add('hidden'); $('#admin').classList.remove('hidden');
    const s = data.server, totalItems = Object.values(data.items_by_kind).reduce((a, b) => a + b, 0);
    $('#persist').innerHTML = s.persistent_storage ? '' : '<div class="notice" style="margin-bottom:22px">The API is using SQLite on an ephemeral disk: all accounts (including this one) are erased on every redeploy. Connect a Postgres database via DATABASE_URL to make them permanent.</div>';
    $('#kpis').innerHTML = [
      [data.users.length, 'Registered users'], [totalItems, 'Saved items'],
      [s.database === 'postgres' ? 'Postgres' : 'SQLite', 'Database'], [fmtUp(s.uptime), `API uptime · ${s.rss_mb ?? '?'} MB RAM`],
    ].map(([v, k]) => `<div class="stat"><div class="v">${esc(v)}</div><div class="k">${esc(k)}</div></div>`).join('');
    const max = Math.max(1, ...Object.values(data.items_by_kind));
    $('#kinds').innerHTML = Object.entries(data.items_by_kind).sort((a, b) => b[1] - a[1]).map(([k, n]) => `<div class="bar-row"><span style="text-transform:capitalize">${esc(k)}</span><div class="bar"><div style="width:${n / max * 100}%"></div></div><span class="num mono">${n}</span></div>`).join('') || '<p class="muted">Nothing saved yet.</p>';
    $('#recent').innerHTML = data.recent_items.map((r) => `<div class="layer-row" style="display:flex;gap:10px;padding:8px 0;border-bottom:1px solid var(--border);font-size:.84rem"><span class="badge cyan">${esc(r.kind)}</span><span class="grow">${esc(r.name)}<div class="muted" style="font-size:.74rem">${esc(r.username)} · ${fmtDate(r.created_at)}</div></span></div>`).join('') || '<p class="muted">No activity yet.</p>';
    renderUsers();
  }

  function renderUsers() {
    const q = $('#q').value.trim().toLowerCase();
    $('#users').innerHTML = data.users.filter((u) => !q || u.username.toLowerCase().includes(q)).map((u) => `<tr>
      <td><b style="color:#fff">${esc(u.username)}</b> ${u.is_admin ? '<span class="badge violet">admin</span>' : ''}</td>
      <td style="font-size:.78rem">${fmtDate(u.created_at)}</td><td class="num">${u.items}</td><td class="num">${u.fragments}</td>
      <td>${u.is_admin ? '' : `<button class="btn btn-xs btn-ghost" data-del="${u.id}" title="Delete user">${icon('trash')}</button>`}</td></tr>`).join('');
    $$('[data-del]').forEach((b) => b.addEventListener('click', async () => {
      const u = data.users.find((x) => x.id === +b.dataset.del);
      const ok = await modal({ title: 'Delete user?', body: `<p class="text-2">This permanently deletes <b>${esc(u.username)}</b> and all ${u.items} saved items.</p>`, actions: [{ label: 'Cancel', value: false }, { label: 'Delete user', danger: true, value: true }] });
      if (!ok) return;
      try { await api('/admin/users/' + u.id, { method: 'DELETE' }); toast('User deleted', 'ok'); load(); } catch (e) { toast(e.message, 'error'); }
    }));
  }

  // ── Bert cost ledger ──────────────────────────────────────────────────────
  const usd = (v) => (v == null ? '\u2013' : '$' + Number(v).toFixed(v < 1 ? 4 : 2));
  const num = (v) => (v == null ? '\u2013' : Number(v).toLocaleString('en-US'));

  async function loadCosts() {
    let d;
    try { d = await api('/admin/costs'); }
    catch (e) {
      $('#costs').innerHTML = `<p class="muted" style="font-size:.85rem;margin:0">${esc(e.message)}</p>`;
      return;
    }
    const avg = d.avg_cost_per_message;
    const target = d.target_cost_per_message;
    const ok = avg != null && avg <= target;

    // The headline number is useless without saying whether there is enough
    // traffic behind it to mean anything.
    $('#cost-note').textContent = d.enough_data
      ? `${num(d.messages)} messages recorded`
      : `${num(d.messages)} messages so far, too few to trust an average`;

    const rows = d.by_model.map((m) => `<tr><td class="mono">${esc(m.model)}</td>`
      + `<td>${num(m.messages)}</td><td>${usd(m.cost)}</td><td>${usd(m.avg_cost)}</td></tr>`).join('');

    const warn = (d.tier_violations || []).map((v) =>
      `<div class="notice err" style="margin-top:10px;font-size:.82rem">`
      + `<b>${esc(v.tier)}</b> claims ${num(v.claimed)} messages a month, but `
      + `$${v.price.toFixed(2)} at ${usd(v.cost_per_message)} per message supports `
      + `${num(v.allowed)}. Cut the cap or raise the price.</div>`).join('');

    $('#costs').innerHTML = `
      <div class="kpis" style="margin-bottom:14px">
        <div class="kpi"><div class="k">Avg cost / message</div>
          <div class="v" style="color:${avg == null ? 'var(--muted)' : (ok ? 'var(--green)' : '#fca5a5')}">${usd(avg)}</div>
          <div class="muted" style="font-size:.72rem">target ${usd(target)}</div></div>
        <div class="kpi"><div class="k">Total spend</div><div class="v">${usd(d.total_cost_usd)}</div></div>
        <div class="kpi"><div class="k">Cache hit rate</div>
          <div class="v">${(d.cache_hit_rate * 100).toFixed(0)}%</div>
          <div class="muted" style="font-size:.72rem">of input tokens</div></div>
        <div class="kpi"><div class="k">Tool calls</div><div class="v">${num(d.tool_calls)}</div></div>
      </div>
      ${warn}
      <div class="table-wrap"><table class="table"><thead><tr><th>Model</th><th>Messages</th>
        <th>Cost</th><th>Avg</th></tr></thead><tbody>${rows
          || '<tr><td colspan="4" class="muted">No messages recorded yet.</td></tr>'}</tbody></table></div>
      <p class="muted" style="font-size:.76rem;margin:10px 0 0">
        Routing: simple \u2192 ${esc(d.routing.simple)}, standard \u2192 ${esc(d.routing.standard)},
        opt-in \u2192 ${esc(d.routing.complex)}.
        ${d.configured_cost_per_message == null
          ? 'config/pricing.py has no measured cost yet; limits are sized against the target.'
          : 'Measured cost in config/pricing.py: ' + usd(d.configured_cost_per_message) + '.'}</p>`;
  }

  // ── Lab inquiries ─────────────────────────────────────────────────────────
  // The /for-labs form has written to lab_inquiries since Phase 2, and the
  // read route existed, but no page ever called it, so every lead submitted
  // was invisible. The brief treats these as the single most important thing
  // to answer within a day, so they lead with their age.
  let inquiries = [];

  function age(iso) {
    if (!iso) return '';
    const hours = (Date.now() - new Date(String(iso).replace(' ', 'T') + (/[Z+]/.test(iso) ? '' : 'Z'))) / 3.6e6;
    if (hours < 1) return 'just now';
    if (hours < 48) return Math.round(hours) + 'h old';
    return Math.round(hours / 24) + 'd old';
  }

  function renderInquiries() {
    const open = inquiries.filter((r) => !r.handled);
    $('#inq-note').textContent = inquiries.length
      ? `${open.length} waiting · ${inquiries.length} total`
      : 'No lab inquiries yet';
    if (!inquiries.length) {
      $('#inquiries').innerHTML = '<p class="muted" style="font-size:.85rem;margin:0">Nothing has come in through the For labs form yet.</p>';
      return;
    }
    $('#inquiries').innerHTML = inquiries.map((r) => {
      const late = !r.handled && age(r.created_at).endsWith('h old') && parseInt(age(r.created_at), 10) >= 24;
      return `<div class="card" style="padding:14px;margin-bottom:10px;${r.handled ? 'opacity:.55' : ''}">
        <div class="row-between" style="gap:10px;align-items:flex-start">
          <div class="grow">
            <b style="color:#fff">${esc(r.name || 'Someone')}</b>
            ${r.institution ? `<span class="muted"> · ${esc(r.institution)}</span>` : ''}
            ${r.group_size ? `<span class="badge cyan" style="margin-left:6px">${esc(r.group_size)}</span>` : ''}
            ${r.handled ? '<span class="badge" style="margin-left:6px">followed up</span>'
              : `<span class="badge ${late ? 'red' : 'violet'}" style="margin-left:6px">${esc(age(r.created_at))}</span>`}
            <div style="font-size:.82rem;margin-top:4px"><a href="mailto:${esc(r.email)}">${esc(r.email)}</a>
              <span class="muted"> · ${fmtDate(r.created_at)}${r.source ? ' · from ' + esc(r.source) : ''}</span></div>
            ${r.message ? `<p class="text-2" style="font-size:.85rem;margin:8px 0 0;white-space:pre-wrap">${esc(r.message)}</p>` : ''}
            ${r.notes ? `<p class="muted" style="font-size:.79rem;margin:8px 0 0">Note: ${esc(r.notes)}</p>` : ''}
          </div>
          <div style="display:flex;gap:6px;flex-shrink:0">
            <button class="btn btn-xs btn-ghost" data-inq-note="${r.id}">Note</button>
            <button class="btn btn-xs ${r.handled ? 'btn-ghost' : 'btn-primary'}" data-inq="${r.id}">${r.handled ? 'Reopen' : 'Mark followed up'}</button>
          </div>
        </div></div>`;
    }).join('');

    const patch = async (id, payload) => {
      try {
        const d = await api('/admin/inquiries/' + id, { method: 'POST', body: payload });
        inquiries = inquiries.map((x) => (x.id === id ? d.inquiry : x));
        renderInquiries();
      } catch (e) { toast(e.message, 'error'); }
    };
    $$('[data-inq]').forEach((b) => b.addEventListener('click', () => {
      const r = inquiries.find((x) => x.id === +b.dataset.inq);
      patch(r.id, { handled: !r.handled });
    }));
    $$('[data-inq-note]').forEach((b) => b.addEventListener('click', async () => {
      const r = inquiries.find((x) => x.id === +b.dataset.inqNote);
      // The modal removes its own node before it resolves, so the value has
      // to be read inside the action rather than looked up afterwards.
      const val = await modal({
        title: 'Note on this lead',
        body: `<textarea class="input" id="inq-note-text" rows="4" placeholder="What you said, and what happens next">${esc(r.notes || '')}</textarea>`,
        actions: [
          { label: 'Cancel', value: null },
          { label: 'Save note', primary: true, value: (m) => m.querySelector('#inq-note-text').value },
        ],
      });
      if (val == null) return;
      patch(r.id, { notes: val });
    }));
  }

  async function loadInquiries() {
    try { inquiries = (await api('/admin/inquiries')).inquiries || []; }
    catch (e) {
      $('#inquiries').innerHTML = `<p class="muted" style="font-size:.85rem;margin:0">${esc(e.message)}</p>`;
      return;
    }
    renderInquiries();
  }

  // ── Outreach ──────────────────────────────────────────────────────────────
  // Preview is free and sends nothing. Sending is one button and is the only
  // thing on this deployment that makes an email go out, because there is no
  // scheduler: that is said on the panel rather than left to be discovered.
  async function loadOutreach() {
    let d;
    try { d = await api('/admin/outreach'); }
    catch (e) {
      $('#outreach').innerHTML = `<p class="muted" style="font-size:.85rem;margin:0">${esc(e.message)}</p>`;
      return;
    }
    const a = d.activation || [], n = d.course_nudge || [];
    $('#out-note').textContent = `${a.length + n.length} waiting to be sent`;
    const list = (label, rows) => rows.length
      ? `<div style="margin-bottom:12px"><label class="label">${esc(label)} (${rows.length})</label>
          <div style="font-size:.82rem;color:var(--text-2);margin-top:5px;line-height:1.7">${
            rows.map((x) => esc(x)).join('<br>')}</div></div>`
      : `<div style="margin-bottom:12px"><label class="label">${esc(label)}</label>
          <div class="muted" style="font-size:.82rem;margin-top:5px">Nobody.</div></div>`;
    $('#outreach').innerHTML =
      list('Activation: signed up, ran nothing', a)
      + list('Nudge: started a course, stalled', n)
      + (d.smtp_configured
        ? `<button class="btn btn-sm btn-primary" id="out-send"${a.length + n.length ? '' : ' disabled'}>Send these now</button>`
        : '<div class="notice warn" style="font-size:.82rem;margin:0">'
          + '<b>No SMTP configured.</b> Set SMTP_HOST and the other SMTP_* variables '
          + 'before anything can be sent.</div>')
      + `<p class="muted" style="font-size:.78rem;margin:11px 0 0;line-height:1.6">${esc(d.note || '')}</p>`;

    const btn = $('#out-send');
    btn && btn.addEventListener('click', async () => {
      const ok = await modal({
        title: 'Send these emails?',
        body: `<p class="text-2">${a.length} activation and ${n.length} nudge
          email${a.length + n.length === 1 ? '' : 's'} go out now. Each person is
          written to once, ever, for each reason: this cannot be undone and
          cannot be repeated.</p>`,
        actions: [{ label: 'Cancel', value: false },
                  { label: 'Send', primary: true, value: true }],
      });
      if (!ok) return;
      btn.disabled = true;
      try {
        const r = await api('/admin/outreach', { method: 'POST', body: {} });
        toast(`Sent ${(r.activation || []).length + (r.course_nudge || []).length}`, 'ok');
        loadOutreach();
      } catch (e) { toast(e.message, 'error'); btn.disabled = false; }
    });
  }

  $('#q').addEventListener('input', SB.debounce(renderUsers, 150));
  $('#refresh').addEventListener('click', () => { load(); loadCosts(); loadInquiries(); loadOutreach(); });
  load();
  loadCosts();
  loadInquiries();
  loadOutreach();
})();
