/* The library: conversations, saved prompts, projects and storage. */
(function () {
  const { api, esc, $, $$, toast, modal, promptText, fmt, reportError } = SB;
  let starters = [];
  let promptLimit = null;

  function bytes(n) {
    if (n === null || n === undefined) return '–';
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0, v = Number(n);
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i += 1; }
    return (v >= 10 || i === 0 ? Math.round(v) : v.toFixed(1)) + ' ' + u[i];
  }

  function when(ts) {
    if (!ts) return '';
    const d = new Date(ts.replace(' ', 'T') + (/[Zz]|[+-]\d\d:?\d\d$/.test(ts) ? '' : 'Z'));
    if (isNaN(d)) return esc(ts);
    const days = (Date.now() - d.getTime()) / 86400000;
    if (days < 1) return 'today';
    if (days < 2) return 'yesterday';
    if (days < 30) return Math.floor(days) + ' days ago';
    return d.toLocaleDateString();
  }

  // ── Storage ───────────────────────────────────────────────────────────────
  async function loadStorage() {
    try {
      const s = await api('/storage');
      const meter = $('#lb-meter');
      if (s.limit === null) {
        $('#lb-storage-text').textContent = bytes(s.used) + ' used';
        meter.querySelector('i').style.width = '4%';
        $('#lb-storage-note').textContent = 'Your plan has no storage cap.';
        return;
      }
      $('#lb-storage-text').textContent = `${bytes(s.used)} of ${bytes(s.limit)}`;
      meter.querySelector('i').style.width = Math.min(100, s.percent) + '%';
      meter.className = 'meter' + (s.over ? ' over' : (s.warn ? ' warn' : ''));
      $('#lb-storage-note').textContent = s.over
        ? 'You are over your storage limit. Nothing has been deleted: new saves are '
          + 'refused until you free space or move to a larger plan.'
        : (s.warn
          ? 'You are close to your limit. Nothing is ever deleted without warning you first.'
          : 'Saved runs, structures and molecules count towards this.');
    } catch (e) { /* storage is informational; the page still works */ }
  }

  // ── Conversations ─────────────────────────────────────────────────────────
  async function loadConversations(q) {
    const box = $('#lb-convs');
    box.innerHTML = '<div class="skeleton" style="height:64px"></div>';
    try {
      const d = await api('/conversations' + (q ? '?q=' + encodeURIComponent(q) : ''));
      if (!d.conversations.length) {
        box.innerHTML = q
          ? '<p class="muted" style="font-size:.86rem">Nothing matched that search.</p>'
          : '<p class="muted" style="font-size:.86rem">No conversations yet. '
            + '<a href="bert">Ask Bert something</a> and it will appear here.</p>';
        return;
      }
      box.innerHTML = d.conversations.map((c) => `
        <div class="lb-row${c.locked ? ' locked' : ''}" data-id="${c.id}">
          <div>
            <div class="t">${esc(c.title)}</div>
            <div class="m">${c.message_n} message${c.message_n === 1 ? '' : 's'} · ${when(c.updated_at)}</div>
          </div>
          <div class="acts">
            <a class="btn btn-sm" href="bert?conversation=${c.id}">Open</a>
            <button class="btn btn-sm" data-rename="${c.id}">Rename</button>
            <button class="btn btn-sm" data-export="${c.id}">Export</button>
            <button class="btn btn-sm" data-del="${c.id}">Delete</button>
          </div>
        </div>`).join('');

      if (d.kept !== null && d.conversations.length > d.kept) {
        box.insertAdjacentHTML('beforeend',
          `<div class="notice info" style="margin-top:14px">Your plan keeps the most recent
           ${d.kept} conversations. Older ones are shown read-only and are never deleted.
           <a href="pricing">See plans</a>.</div>`);
      }

      $$('#lb-convs [data-rename]').forEach((b) => b.addEventListener('click', async () => {
        const row = b.closest('.lb-row');
        const cur = row.querySelector('.t').textContent;
        const name = await promptText('Rename conversation', 'Name', cur);
        if (!name) return;
        try {
          await api('/conversations/' + b.dataset.rename, { method: 'PATCH', body: { title: name } });
          loadConversations($('#lb-q').value.trim());
        } catch (e) { toast(e.message || 'Could not rename', 'error'); }
      }));

      $$('#lb-convs [data-export]').forEach((b) => b.addEventListener('click', async () => {
        try {
          const res = await api('/conversations/' + b.dataset.export + '/export', { raw: true });
          const text = await res.text();
          SB.download(text, 'conversation-' + b.dataset.export + '.md', 'text/markdown');
        } catch (e) { toast(e.message || 'Could not export', 'error'); }
      }));

      $$('#lb-convs [data-del]').forEach((b) => b.addEventListener('click', async () => {
        const row = b.closest('.lb-row');
        const title = row.querySelector('.t').textContent;
        const ok = await modal({
          title: 'Delete this conversation?',
          body: `<p class="text-2">“${esc(title)}” and all of its messages will be `
                + 'permanently deleted. This cannot be undone.</p>',
          actions: [{ label: 'Cancel', value: false },
                    { label: 'Delete', danger: true, value: true }],
        });
        if (!ok) return;
        try {
          await api('/conversations/' + b.dataset.del, { method: 'DELETE' });
          toast('Conversation deleted');
          loadConversations($('#lb-q').value.trim());
          loadStorage();
        } catch (e) { toast(e.message || 'Could not delete', 'error'); }
      }));
    } catch (e) {
      await reportError(e);
      box.innerHTML = '<p class="muted" style="font-size:.86rem">Could not load conversations.</p>';
    }
  }

  // ── Prompts ───────────────────────────────────────────────────────────────
  function templateHtml(t) {
    return esc(t).replace(/\{([a-zA-Z][a-zA-Z0-9_]*)\}/g, '<var>{$1}</var>');
  }

  async function runPrompt(template, variables) {
    if (!variables.length) { location.href = 'bert?q=' + encodeURIComponent(template); return; }
    const fields = variables.map((v) =>
      `<label class="var-row"><span>${esc(v)}</span>
        <input class="input" data-var="${esc(v)}" placeholder="${esc(v)}"></label>`).join('');
    // The values are read inside the modal's own action. Reading [data-var]
    // after it resolves would find nothing, because the modal removes its DOM
    // before the promise settles.
    const values = await modal({
      title: 'Fill in the prompt',
      body: `<div class="tpl" style="font-family:var(--mono);font-size:.8rem;margin-bottom:14px">
               ${templateHtml(template)}</div>${fields}`,
      actions: [{ label: 'Cancel', value: null },
                { label: 'Run with Bert',
                  primary: true,
                  value: (m) => {
                    const out = {};
                    m.querySelectorAll('[data-var]').forEach((inp) => {
                      out[inp.dataset.var] = inp.value.trim();
                    });
                    return out;
                  } }],
    });
    if (!values) return;
    let filled = template;
    Object.keys(values).forEach((k) => {
      if (values[k]) filled = filled.split('{' + k + '}').join(values[k]);
    });
    location.href = 'bert?q=' + encodeURIComponent(filled);
  }

  function promptCard(p, isStarter) {
    return `<div class="pr-card" data-tpl="${esc(p.template)}" data-vars="${esc((p.variables || []).join(','))}">
      <div style="display:flex;justify-content:space-between;gap:12px;align-items:baseline">
        <strong style="font-size:.9rem">${esc(p.name)}</strong>
        ${isStarter ? '' : `<span class="muted" style="font-size:.74rem">${p.uses || 0} use${p.uses === 1 ? '' : 's'}</span>`}
      </div>
      <div class="tpl">${templateHtml(p.template)}</div>
      <div class="row" style="gap:7px;flex-wrap:wrap">
        <button class="btn btn-sm btn-primary" data-run>Run</button>
        ${isStarter
          ? '<button class="btn btn-sm" data-save>Save to my prompts</button>'
          : `<button class="btn btn-sm" data-del-prompt="${p.id}">Delete</button>`}
      </div>
    </div>`;
  }

  function wirePromptCards(root) {
    $$(root + ' .pr-card').forEach((card) => {
      const tpl = card.dataset.tpl;
      const vars = card.dataset.vars ? card.dataset.vars.split(',') : [];
      const run = card.querySelector('[data-run]');
      if (run) run.addEventListener('click', () => runPrompt(tpl, vars));
      const save = card.querySelector('[data-save]');
      if (save) save.addEventListener('click', async () => {
        const name = card.querySelector('strong').textContent;
        try {
          await api('/prompts', { body: { name, template: tpl } });
          toast('Saved');
          loadPrompts();
        } catch (e) { toast(e.message || 'Could not save', 'error'); }
      });
      const del = card.querySelector('[data-del-prompt]');
      if (del) del.addEventListener('click', async () => {
        const ok = await modal({
          title: 'Delete this prompt?',
          body: '<p class="text-2">The saved prompt will be removed. This cannot be undone.</p>',
          actions: [{ label: 'Cancel', value: false },
                    { label: 'Delete', danger: true, value: true }],
        });
        if (!ok) return;
        try {
          await api('/prompts/' + del.dataset.delPrompt, { method: 'DELETE' });
          loadPrompts();
        } catch (e) { toast(e.message || 'Could not delete', 'error'); }
      });
    });
  }

  async function loadPrompts() {
    const box = $('#lb-prompts');
    try {
      const d = await api('/prompts');
      starters = d.starters || [];
      promptLimit = d.limit;
      $('#lb-prompt-count').textContent = d.limit === null
        ? `${d.prompts.length} saved`
        : `${d.prompts.length} of ${d.limit} saved`;
      box.innerHTML = d.prompts.length
        ? d.prompts.map((p) => promptCard(p, false)).join('')
        : '<p class="muted" style="font-size:.86rem">No saved prompts yet. Start from a starter below.</p>';
      wirePromptCards('#lb-prompts');
      $('#lb-starter-list').innerHTML = starters.map((p) => promptCard(p, true)).join('');
      wirePromptCards('#lb-starter-list');
    } catch (e) {
      await reportError(e);
      box.innerHTML = '<p class="muted" style="font-size:.86rem">Could not load prompts.</p>';
    }
  }

  // ── Projects ──────────────────────────────────────────────────────────────
  async function loadProjects() {
    const box = $('#lb-projects');
    try {
      const d = await api('/projects');
      box.innerHTML = d.projects.length ? d.projects.map((p) => `
        <div class="lb-row">
          <div>
            <div class="t">${esc(p.name)}</div>
            <div class="m">${p.items} item${p.items === 1 ? '' : 's'} · ${p.conversations} conversation${p.conversations === 1 ? '' : 's'}${p.description ? ' · ' + esc(p.description) : ''}</div>
          </div>
          <div class="acts"><button class="btn btn-sm" data-del-proj="${p.id}">Delete</button></div>
        </div>`).join('')
        : '<p class="muted" style="font-size:.86rem">No projects yet. A project groups conversations, saved runs and molecules under one name.</p>';
      $$('#lb-projects [data-del-proj]').forEach((b) => b.addEventListener('click', async () => {
        const ok = await modal({
          title: 'Delete this project?',
          body: '<p class="text-2">The project grouping is removed. <strong>Nothing inside it '
                + 'is deleted</strong> and everything stays in your workspace.</p>',
          actions: [{ label: 'Cancel', value: false },
                    { label: 'Delete project', danger: true, value: true }],
        });
        if (!ok) return;
        try {
          await api('/projects/' + b.dataset.delProj, { method: 'DELETE' });
          loadProjects();
        } catch (e) { toast(e.message || 'Could not delete', 'error'); }
      }));
    } catch (e) {
      await reportError(e);
      box.innerHTML = '<p class="muted" style="font-size:.86rem">Could not load projects.</p>';
    }
  }

  // ── Wiring ────────────────────────────────────────────────────────────────
  $$('[data-tab]').forEach((b) => b.addEventListener('click', () => {
    $$('[data-tab]').forEach((o) => o.classList.toggle('active', o === b));
    ['conversations', 'prompts', 'projects'].forEach((t) => {
      $('#tab-' + t).hidden = t !== b.dataset.tab;
    });
    if (b.dataset.tab === 'prompts') loadPrompts();
    if (b.dataset.tab === 'projects') loadProjects();
  }));

  let searchTimer = null;
  $('#lb-q').addEventListener('input', (e) => {
    clearTimeout(searchTimer);
    const v = e.target.value.trim();
    searchTimer = setTimeout(() => loadConversations(v), 220);
  });

  $('#lb-show-starters').addEventListener('click', () => {
    const el = $('#lb-starters');
    el.hidden = !el.hidden;
  });

  $('#lb-new-prompt').addEventListener('click', async () => {
    // Not promptText: its input caps at 120 characters, which would silently
    // truncate a real prompt. A template needs a textarea.
    const got = await modal({
      title: 'New prompt',
      body: `<label class="field"><span>Name</span>
               <input class="input" id="np-name" maxlength="120" placeholder="Dock and profile"></label>
             <label class="field"><span>Prompt. Use {braces} for the parts that change.</span>
               <textarea class="input" id="np-tpl" rows="4"
                 placeholder="dock {ligand} into {pdb_id} and profile the best pose"></textarea></label>`,
      actions: [{ label: 'Cancel', value: null },
                { label: 'Save', primary: true, value: (m) => ({
                  name: m.querySelector('#np-name').value.trim(),
                  template: m.querySelector('#np-tpl').value.trim(),
                }) }],
    });
    if (!got || !got.name || !got.template) return;
    const { name, template } = got;
    try {
      await api('/prompts', { body: { name, template } });
      toast('Saved');
      loadPrompts();
    } catch (e) { toast(e.message || 'Could not save', 'error'); }
  });

  $('#lb-new-project').addEventListener('click', async () => {
    const name = await promptText('New project', 'Name');
    if (!name) return;
    try {
      await api('/projects', { body: { name } });
      loadProjects();
    } catch (e) { toast(e.message || 'Could not create', 'error'); }
  });

  if (!SB.auth.loggedIn()) {
    $('#lb-signin').classList.remove('hidden');
  } else {
    $('#lb-main').classList.remove('hidden');
    loadStorage();
    loadConversations('');
  }
}());
