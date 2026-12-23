/* Synthesisability -- SA and NP scores with their published basis. */
(function () {
  const { esc } = window.SB;
  const { toolPage, stats, basis, pill } = window.SB.tk;

  function saTone(v) { return v < 3.5 ? 'good' : v < 6 ? 'warn' : 'bad'; }

  toolPage({
    endpoint: '/synthesis',
    submit: 'Score',
    fields: [{
      id: 'smiles', label: 'Molecule, as SMILES',
      value: window.SB.param('smiles') || 'CC(=O)Oc1ccccc1C(=O)O',
      hint: 'Both scores are fragment-frequency statistics: they say how usual '
          + 'a molecule looks, not whether a route to it exists.',
    }],
    render(d) {
      const sa = d.sa_score;
      const head = stats([
        ['Synthetic accessibility', sa === null ? null : sa, d.sa_scale],
        ['Natural-product likeness', d.np_score === null ? null : d.np_score, d.np_scale],
        ['Heavy atoms', d.heavy_atoms],
        ['Rings', d.rings],
        ['Stereocentres', d.stereocentres],
        ['Fraction sp3', d.fraction_sp3],
        ['Spiro atoms', d.spiro_atoms],
        ['Bridgeheads', d.bridgehead_atoms],
      ]);
      const verdict = sa === null ? '' :
        `<div class="notice ${saTone(sa) === 'good' ? 'info' : saTone(sa)}" style="margin:0 0 16px">
           <strong>${esc(d.sa_reading)}</strong>: an SA score of ${sa}
           on a 1 (easy) to 10 (hard) scale.</div>`;
      const cites = [d.sa_citation, d.np_citation].filter(Boolean);
      return verdict + head +
        (cites.length ? `<div class="tk-section"><h3>Published basis</h3>
          ${cites.map((c) => `<p class="tk-note" style="margin-top:4px">${esc(c)}</p>`).join('')}</div>` : '') +
        (d.sa_note ? `<p class="tk-note">${esc(d.sa_note)}</p>` : '') +
        (d.np_note ? `<p class="tk-note">${esc(d.np_note)}</p>` : '') +
        basis(d);
    },
  });
})();
