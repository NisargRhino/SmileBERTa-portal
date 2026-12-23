/* Literature Search -- Europe PMC, abstracts and preprints included. */
(function () {
  const { esc } = window.SB;
  const { toolPage, table, basis, pill, link } = window.SB.tk;

  toolPage({
    endpoint: '/literature',
    submit: 'Search',
    fields: [
      { id: 'query', label: 'Target, compound, method or full query', mono: false,
        placeholder: 'EGFR T790M resistance',
        hint: 'Europe PMC query syntax works here, so AUTH:"Smith" and '
            + 'PUB_YEAR:2025 narrow things down.' },
      { id: 'open_access_only', label: 'Open access only', type: 'checkbox' },
    ],
    payload: (v) => ({ query: v.query, limit: 15, open_access_only: v.open_access_only }),
    empty: (d) => (d.count ? null : 'Europe PMC returned nothing for that query.'),
    render(d) {
      const rows = d.results.map((p) => `
        <article class="panel" style="margin-bottom:11px"><div class="panel-body">
          <h3 style="margin:0 0 6px;font-size:.95rem;line-height:1.45">
            ${link(p.url, p.title || 'Untitled')}</h3>
          <p class="muted" style="font-size:.76rem;margin:0 0 8px">
            ${esc(p.authors || 'Authors not listed')}</p>
          <p style="font-size:.76rem;margin:0 0 9px;display:flex;gap:7px;flex-wrap:wrap">
            ${p.journal ? pill(p.journal) : ''}
            ${p.year ? pill(p.year) : ''}
            ${p.citations !== null && p.citations !== undefined ? pill(p.citations + ' citations') : ''}
            ${p.open_access ? pill('open access', 'good') : ''}
            ${p.preprint ? pill('preprint, not peer reviewed', 'warn') : ''}
          </p>
          ${p.abstract ? `<p style="font-size:.82rem;line-height:1.65;margin:0;color:var(--muted)">${esc(p.abstract)}</p>` : '<p class="muted" style="font-size:.78rem;margin:0">No abstract indexed.</p>'}
        </div></article>`).join('');
      return `<p class="tk-note" style="margin-top:0">Showing ${d.count} of
        ${esc(String(d.total_available || d.count))} matches, most cited first.</p>
        ${rows}${basis(d)}`;
    },
  });
})();
