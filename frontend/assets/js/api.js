/* API keys. The page that makes `api_calls_per_month` a real pricing row.
   A key authenticates as its owner on the endpoints that already exist, so
   there is nothing to document here beyond the header and the limits. */
(function () {
  const { $, $$, api, auth, esc, icon, toast, modal, copy } = SB;
  let state = null;

  function fmtDate(iso) {
    if (!iso) return 'never';
    const d = new Date(String(iso).replace(' ', 'T') + (/[Z+]/.test(iso) ? '' : 'Z'));
    return isNaN(d) ? String(iso) : d.toLocaleString();
  }

  function renderExample() {
    // Written against the live API base so a copied command works as pasted,
    // rather than against a placeholder host somebody has to substitute.
    $('#ak-example').innerHTML =
      `<span class="c"># Properties and drug-likeness for one molecule</span>\n`
      + `curl -s ${esc(SB.API)}/analyze \\\n`
      + `  -H "Authorization: Bearer $SMILEBERTA_KEY" \\\n`
      + `  -H "Content-Type: application/json" \\\n`
      + `  -d '{"smiles":"CC(=O)Oc1ccccc1C(=O)O"}'\n\n`
      + `<span class="c"># ADMET profile</span>\n`
      + `curl -s ${esc(SB.API)}/admet \\\n`
      + `  -H "Authorization: Bearer $SMILEBERTA_KEY" \\\n`
      + `  -H "Content-Type: application/json" \\\n`
      + `  -d '{"smiles":"CC(=O)Oc1ccccc1C(=O)O"}'\n\n`
      + `<span class="c"># Docking runs on its own host and returns a job id to poll</span>\n`
      + `curl -s ${esc(SB.DOCK_API)}/dock \\\n`
      + `  -H "Content-Type: application/json" \\\n`
      + `  -d '{"receptor_pdb":"...","ligand_smiles":"NC(=N)c1ccccc1",\n`
      + `       "center":[-1.76,14.46,16.92],"size":[20,20,20],"consensus":true}'`;
  }

  function renderList() {
    const keys = state.keys || [];
    const live = keys.filter((k) => !k.revoked_at).length;
    $('#ak-usage').textContent = state.allowance
      ? `${state.used || 0} of ${state.allowance} calls this period · ${live} active key${live === 1 ? '' : 's'}`
      : `${live} key${live === 1 ? '' : 's'} · no API allowance on this plan`;

    if (!keys.length) {
      $('#ak-list').innerHTML =
        '<p class="muted" style="font-size:.86rem;margin:0">No keys yet.</p>';
      return;
    }
    $('#ak-list').innerHTML = keys.map((k) => `
      <div class="key-row${k.revoked_at ? ' dead' : ''}">
        <div>
          <div class="t">${esc(k.prefix)}…${k.revoked_at ? ' <span class="badge">revoked</span>' : ''}</div>
          <div class="m">${k.name ? esc(k.name) + ' · ' : ''}created ${esc(fmtDate(k.created_at))}
            · last used ${esc(fmtDate(k.last_used_at))} · ${k.calls || 0} call${k.calls === 1 ? '' : 's'}</div>
        </div>
        <div>${k.revoked_at ? '' : `<button class="btn btn-xs btn-ghost" data-revoke="${k.id}">Revoke</button>`}</div>
      </div>`).join('');

    $$('[data-revoke]').forEach((b) => b.addEventListener('click', async () => {
      const ok = await modal({
        title: 'Revoke this key?',
        body: '<p class="text-2">Anything using it stops working immediately. The key '
            + 'stays in the list, marked revoked, so the record of what it did is kept. '
            + 'This cannot be undone: a new key is a new value.</p>',
        actions: [{ label: 'Cancel', value: false },
                  { label: 'Revoke', danger: true, value: true }],
      });
      if (!ok) return;
      try {
        const d = await api(`/account/api-keys/${b.dataset.revoke}/revoke`, { method: 'POST', body: {} });
        state.keys = d.keys;
        toast('Key revoked', 'ok');
        renderList();
      } catch (e) { toast(e.message, 'error'); }
    }));
  }

  async function load() {
    if (!auth.loggedIn()) { $('#ak-signin').classList.remove('hidden'); return; }
    $('#ak-main').classList.remove('hidden');
    renderExample();
    try { state = await api('/account/api-keys'); }
    catch (e) { toast(e.message, 'error'); return; }
    if (!state.usable) {
      const n = $('#ak-plan');
      n.classList.remove('hidden');
      n.innerHTML = `<b>Your plan includes no API calls.</b> ${esc(state.message || '')}
        <a href="pricing">See the plans</a>. You can still create a key; it will be
        refused on the first request.`;
    }
    renderList();
  }

  $('#ak-create').addEventListener('click', async () => {
    const btn = $('#ak-create');
    btn.disabled = true;
    try {
      const d = await api('/account/api-keys', { method: 'POST', body: { name: $('#ak-name').value.trim() } });
      $('#ak-name').value = '';
      // Shown once and never again, because only a hash is kept. The copy
      // button is next to it for that reason.
      $('#ak-new').innerHTML = `
        <div class="notice" style="margin-bottom:14px">
          <b>${esc(d.warning)}</b>
          <div class="key-reveal" id="ak-value">${esc(d.created.key)}</div>
          <button class="btn btn-xs" id="ak-copy">Copy key</button>
        </div>`;
      $('#ak-copy').addEventListener('click', () => {
        copy(d.created.key);
        toast('Key copied', 'ok');
      });
      state = await api('/account/api-keys');
      renderList();
    } catch (e) { toast(e.message, 'error'); }
    finally { btn.disabled = false; }
  });

  load();
}());
