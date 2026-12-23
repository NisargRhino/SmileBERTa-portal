/* Protein Domains -- InterPro annotation for a UniProt entry. */
(function () {
  const { esc } = window.SB;
  const { toolPage, table, basis, pill, link } = window.SB.tk;

  toolPage({
    endpoint: '/domains',
    submit: 'Fetch domains',
    fields: [{
      id: 'accession', label: 'UniProt accession', placeholder: 'P00533',
      hint: 'A protein is not one thing. Knowing where the domains start and '
          + 'stop is what makes a sequence identity figure mean anything.',
    }],
    empty: (d) => (d.found ? null : d.message),
    render(d) {
      const domains = d.entries.filter((e) => e.type === 'domain');
      const other = d.entries.filter((e) => e.type !== 'domain');
      const cols = [
        { label: 'Entry', html: true, get: (e) => link(e.url, e.id) },
        { label: 'Name', get: (e) => e.name },
        { label: 'Type', html: true, get: (e) => pill(String(e.type || '').replace(/_/g, ' ')) },
        { label: 'Residues', mono: true,
          get: (e) => (e.locations || []).map((l) => `${l.start}–${l.end}`).join(', ') },
      ];
      return `<div class="tk-section" style="margin-top:0"><h3>Domains (${domains.length})</h3>
          ${table(cols, domains) || '<p class="muted" style="font-size:.82rem">InterPro annotates no discrete domains on this entry.</p>'}</div>
        <div class="tk-section"><h3>Families and superfamilies (${other.length})</h3>
          ${table(cols, other)}</div>${basis(d)}`;
    },
  });
})();
