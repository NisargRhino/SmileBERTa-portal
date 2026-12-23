/* Tautomer Explorer -- the forms a molecule can take, and which to dock. */
(function () {
  const { esc, depictSVG } = window.SB;
  const { toolPage, basis, pill } = window.SB.tk;

  toolPage({
    endpoint: '/tautomers',
    submit: 'Enumerate',
    fields: [{
      id: 'smiles', label: 'Molecule, as SMILES', placeholder: 'Oc1ccccn1',
      value: window.SB.param('smiles') || 'Oc1ccccn1',
      hint: 'The default is 2-hydroxypyridine, whose predominant form is the '
          + 'pyridone, which offers a different set of donors to the same pocket.',
    }],
    render(d) {
      const cards = d.tautomers.map((t, i) => `
        <div class="sc-card">
          <div class="pic" data-smi="${esc(t.smiles)}" style="min-height:130px"></div>
          <div class="meta">
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px">
              ${t.canonical ? pill('canonical', 'good') : pill('tautomer ' + (i + 1))}
              ${pill(t.hbd + ' donors')}${pill(t.hba + ' acceptors')}
            </div>
            <div class="smi">${esc(t.smiles)}</div>
          </div>
        </div>`).join('');
      return `<p class="tk-note" style="margin-top:0">
          ${d.count} distinct tautomer${d.count === 1 ? '' : 's'}${d.truncated ? `, showing ${d.returned}` : ''}.
          Donor and acceptor counts are what change a docking answer.</p>
        <div class="sc-cards">${cards}</div>${basis(d)}`;
    },
    async afterRender(d, out) {
      for (const el of out.querySelectorAll('.pic[data-smi]')) {
        try { el.innerHTML = await depictSVG(el.dataset.smi, { width: 180, height: 130 }); }
        catch (e) { el.innerHTML = '<span class="muted" style="font-size:.7rem">no preview</span>'; }
      }
    },
  });
})();
