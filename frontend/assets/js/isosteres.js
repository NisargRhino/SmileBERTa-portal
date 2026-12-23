/* Bioisostere Finder -- cited replacements for the groups actually present. */
(function () {
  const { esc, depictSVG } = window.SB;
  const { toolPage, basis, pill } = window.SB.tk;

  toolPage({
    endpoint: '/isosteres',
    submit: 'Find replacements',
    fields: [{
      id: 'smiles', label: 'Molecule, as SMILES',
      value: window.SB.param('smiles') || 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
      hint: 'Only groups genuinely present in the structure are matched, so '
          + 'nothing is suggested for a group you do not have.',
    }],
    empty: (d) => (d.groups_found ? null : d.no_hits_note),
    render(d) {
      const blocks = d.suggestions.map((h) => `
        <div class="panel" style="margin-bottom:13px"><div class="panel-body">
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:9px">
            <h3 style="margin:0;font-size:.95rem">${esc(h.group)}</h3>
            ${pill(h.occurrences + '× in this molecule')}
            <span style="font-family:var(--mono);font-size:.7rem;color:var(--faint)">${esc(h.smarts)}</span>
          </div>
          <p style="font-size:.84rem;line-height:1.65;color:var(--muted);margin:0 0 11px">${esc(h.why)}</p>
          <div class="sc-cards">
            ${h.replacements.map((r) => `
              <div class="sc-card">
                <div class="pic" data-smi="${esc(r.smiles)}" style="min-height:110px"></div>
                <div class="meta"><div style="font-weight:600;font-size:.82rem">${esc(r.name)}</div>
                  <div class="smi">${esc(r.smiles)}</div></div>
              </div>`).join('')}
          </div>
          <p class="tk-note">${esc(h.citation)}</p>
        </div></div>`).join('');
      return `<p class="tk-note" style="margin-top:0">${d.groups_found}
        replaceable group${d.groups_found === 1 ? '' : 's'} found.</p>${blocks}${basis(d)}`;
    },
    async afterRender(d, out) {
      for (const el of out.querySelectorAll('.pic[data-smi]')) {
        try { el.innerHTML = await depictSVG(el.dataset.smi, { width: 160, height: 110 }); }
        catch (e) { el.innerHTML = '<span class="muted" style="font-size:.68rem">no preview</span>'; }
      }
    },
  });
})();
