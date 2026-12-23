/* Compound Lookup -- a name, CAS number or InChIKey to a structure. */
(function () {
  const { esc, depictSVG } = window.SB;
  const { toolPage, stats, basis, pill } = window.SB.tk;

  toolPage({
    endpoint: '/compounds',
    submit: 'Look up',
    fields: [{
      id: 'query', label: 'Drug name, CAS number or InChIKey', mono: false,
      placeholder: 'imatinib',
      hint: 'Brand names, INNs and registry numbers all resolve through '
          + 'PubChem’s synonym index. Try "osimertinib", "50-78-2" or an InChIKey.',
    }],
    // A name PubChem does not know is a legitimate answer, not an error.
    empty: (d) => (d.found ? null : d.message),
    render(d) {
      const props = stats([
        ['Formula', d.formula],
        ['Molecular weight', d.mw ? d.mw.toFixed(2) : null, 'g/mol'],
        ['XLogP', d.xlogp === null ? null : d.xlogp, 'PubChem XLogP3'],
        ['TPSA', d.tpsa === null ? null : d.tpsa, 'Å²'],
        ['H-bond donors', d.hbd],
        ['H-bond acceptors', d.hba],
        ['Rotatable bonds', d.rotatable_bonds],
        ['Formal charge', d.charge],
      ]);
      const syn = (d.synonyms || []).length
        ? `<div class="tk-section"><h3>Also known as</h3>
             <p>${d.synonyms.map((s) => pill(s)).join(' ')}</p></div>` : '';
      const many = d.matches > 1
        ? `<p class="tk-note">PubChem matched ${d.matches} records for that name;
             this is the first. Several matches usually means a salt family or a
             set of stereoisomers.</p>` : '';
      return `
        <div class="tk-stats-wrap">${props}</div>
        ${many}
        <div class="panel"><div class="panel-body">
          <div id="cp-pic" style="min-height:150px;display:flex;align-items:center;justify-content:center;background:var(--bg-2);border-radius:10px;margin-bottom:14px"></div>
          <label class="label">SMILES</label>
          <input class="input" readonly value="${esc(d.smiles || '')}"
                 style="font-family:var(--mono);font-size:.8rem">
          <div class="row" style="margin-top:11px;gap:9px;flex-wrap:wrap">
            <button class="btn btn-sm" id="cp-copy">Copy SMILES</button>
            <a class="btn btn-sm" href="admet?smiles=${encodeURIComponent(d.smiles || '')}">Profile ADMET</a>
            <a class="btn btn-sm" href="synthesis?smiles=${encodeURIComponent(d.smiles || '')}">Synthesisability</a>
            <a class="btn btn-sm" href="isosteres?smiles=${encodeURIComponent(d.smiles || '')}">Bioisosteres</a>
            ${d.url ? `<a class="btn btn-sm btn-ghost" href="${esc(d.url)}" target="_blank" rel="noopener">PubChem CID ${esc(String(d.cid))}</a>` : ''}
          </div>
          ${d.iupac_name ? `<p class="tk-note"><strong>IUPAC:</strong> ${esc(d.iupac_name)}</p>` : ''}
          ${d.inchikey ? `<p class="tk-note"><strong>InChIKey:</strong> <span style="font-family:var(--mono)">${esc(d.inchikey)}</span></p>` : ''}
        </div></div>
        ${syn}
        ${basis(d)}`;
    },
    async afterRender(d, out) {
      const pic = out.querySelector('#cp-pic');
      if (pic && d.smiles) {
        try { pic.innerHTML = await depictSVG(d.smiles, { width: 320, height: 200 }); }
        catch (e) { pic.innerHTML = '<span class="muted" style="font-size:.75rem">No preview available</span>'; }
      }
      const copy = out.querySelector('#cp-copy');
      copy && copy.addEventListener('click', () => window.SB.copy(d.smiles));
    },
  });
})();
