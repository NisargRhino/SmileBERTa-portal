/* Target Validation -- Open Targets associations, split by evidence type. */
(function () {
  const { esc } = window.SB;
  const { toolPage, stats, table, basis, pill, link } = window.SB.tk;

  toolPage({
    endpoint: '/disease-targets',
    submit: 'Look up associations',
    fields: [{
      id: 'target', label: 'Gene symbol or Ensembl ID', mono: false,
      placeholder: 'EGFR',
      hint: 'The question that belongs before any docking run: not whether you '
          + 'can bind the protein, but whether binding it helps anyone.',
    }],
    payload: (v) => ({ target: v.target, limit: 25 }),
    empty: (d) => (d.found ? null : d.message),
    render(d) {
      const head = stats([
        ['Symbol', d.symbol],
        ['Ensembl', d.ensembl_id],
        ['Biotype', d.biotype],
        ['Associated diseases', d.total_associations],
      ]);
      const litOnly = d.associations.filter((a) => a.literature_only).length;
      const warn = litOnly
        ? `<div class="notice warn" style="margin:0 0 16px">${litOnly} of these
             associations rest on text mining alone, with no genetic, drug or
             somatic-mutation evidence behind them. A much-studied target
             accumulates score from being written about.</div>` : '';
      return head + warn + table([
        { label: 'Disease', get: (a) => a.disease },
        { label: 'Overall', get: (a) => a.score, mono: true },
        { label: 'Genetic', get: (a) => a.by_datatype.genetic_association, mono: true },
        { label: 'Known drug', get: (a) => a.by_datatype.known_drug, mono: true },
        { label: 'Somatic', get: (a) => a.by_datatype.somatic_mutation, mono: true },
        { label: 'Text mining', get: (a) => a.by_datatype.literature, mono: true },
        { label: 'Evidence', html: true,
          get: (a) => (a.literature_only ? pill('literature only', 'warn')
                      : a.strongest_hard_evidence >= 0.5 ? pill('strong', 'good')
                      : pill('mixed')) },
      ], d.associations, { note: 'Scores are weighted aggregates on a 0-1 scale, not probabilities.' })
        + `<p class="tk-note">${link(d.url, 'Full evidence on the Open Targets Platform')}</p>`
        + basis(d);
    },
  });
})();
