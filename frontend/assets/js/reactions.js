/* Reaction Enumerator -- apply a real reaction and see the products. */
(function () {
  const { esc, api, depictSVG } = window.SB;
  const { toolPage, table, basis, pill } = window.SB.tk;

  // The catalogue comes from the API so the page cannot drift from the
  // reactions the server will actually run.
  let CATALOGUE = [];

  function describe(id) {
    const entry = CATALOGUE.find((r) => r.id === id);
    if (!entry) return '';
    return `<div class="notice info" style="margin-top:11px">
      <strong>${esc(entry.name)}</strong>. ${esc(entry.about)}
      <br><span style="font-family:var(--mono);font-size:.72rem;opacity:.8">${esc(entry.smarts)}</span>
      <br><span style="font-size:.76rem">Needs ${entry.inputs} reactant${entry.inputs === 1 ? '' : 's'}.</span>
    </div>`;
  }

  const page = toolPage({
    endpoint: '/reactions',
    submit: 'Run reaction',
    fields: [
      { id: 'reaction', label: 'Reaction', type: 'select', options: [] },
      { id: 'reactants', label: 'Reactants, one SMILES per line', type: 'textarea',
        rows: 3, value: 'CC(=O)Oc1ccccc1C(=O)O\nCN',
        hint: 'One per line, in the order the reaction expects.' },
    ],
    payload: (v) => ({ reaction: v.reaction,
                       reactants: v.reactants.split('\n').map((s) => s.trim()).filter(Boolean) }),
    empty: (d) => (d.count ? null
      : 'That reaction did not fire on these reactants. The SMARTS is deliberately '
      + 'narrow, so it only matches the groups it is written for.'),
    render(d) {
      return `<p class="tk-note" style="margin-top:0">${d.count} product${d.count === 1 ? '' : 's'}
          from ${esc(d.reactants.join(' + '))}${d.truncated ? ', truncated' : ''}.</p>` +
        table([
          { label: '', html: true, get: (p) => `<div class="rx-pic" data-smi="${esc(p.smiles)}" style="width:150px;height:100px;display:flex;align-items:center;justify-content:center"></div>` },
          { label: 'Product', key: 'smiles', mono: true },
          { label: 'Formula', key: 'formula', mono: true },
          { label: 'MW', key: 'mw', mono: true },
          { label: 'logP', key: 'logp', mono: true },
          { label: 'TPSA', key: 'tpsa', mono: true },
          { label: '', html: true, get: (p) => `<a href="admet?smiles=${encodeURIComponent(p.smiles)}">ADMET</a>` },
        ], d.products) + basis(d);
    },
    async afterRender(d, out) {
      for (const el of out.querySelectorAll('.rx-pic[data-smi]')) {
        try { el.innerHTML = await depictSVG(el.dataset.smi, { width: 150, height: 100 }); }
        catch (e) { el.innerHTML = ''; }
      }
    },
    onReady({ say }) {
      const select = document.getElementById('tk-reaction');
      api('/reactions', { method: 'GET' }).then((d) => {
        CATALOGUE = d.reactions || [];
        select.innerHTML = CATALOGUE.map((r) =>
          `<option value="${esc(r.id)}">${esc(r.name)}</option>`).join('');
        const note = document.createElement('div');
        note.id = 'rx-about';
        select.parentNode.insertBefore(note, select.nextSibling);
        const refresh = () => { note.innerHTML = describe(select.value); };
        select.addEventListener('change', refresh);
        refresh();
      }).catch(() => say('Could not load the reaction list from the API.', 'err'));
    },
  });
})();
