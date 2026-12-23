/* Clinical Trials -- what was actually tried in humans. */
(function () {
  const { esc } = window.SB;
  const { toolPage, table, basis, pill, link } = window.SB.tk;

  // Phase and status carry real meaning, so they are coloured rather than
  // left as plain text: a terminated phase III is a different fact from a
  // recruiting one and should not look the same.
  function statusTone(s) {
    const v = String(s || '').toUpperCase();
    if (v.includes('COMPLETED')) return 'good';
    if (v.includes('TERMINATED') || v.includes('WITHDRAWN') || v.includes('SUSPENDED')) return 'bad';
    if (v.includes('RECRUITING') || v.includes('ACTIVE')) return '';
    return 'warn';
  }

  toolPage({
    endpoint: '/trials',
    submit: 'Search trials',
    fields: [{
      id: 'query', label: 'Drug, target or condition', mono: false,
      placeholder: 'osimertinib',
      hint: 'Searching a target name is the fastest honest answer to '
          + '“has anyone actually tried this”.',
    }],
    payload: (v) => ({ query: v.query, limit: 20 }),
    empty: (d) => (d.count ? null : 'No registered trials match that.'),
    render(d) {
      return `<p class="tk-note" style="margin-top:0">Showing ${d.count} of
        ${esc(String(d.total_available || d.count))} registered studies.</p>` +
        table([
          { label: 'Trial', html: true, get: (t) => link(t.url, t.nct_id) },
          { label: 'Phase', html: true, get: (t) => (t.phase ? pill(t.phase.replace(/PHASE/g, 'Phase ')) : '') },
          { label: 'Status', html: true, get: (t) => (t.status ? pill(t.status.replace(/_/g, ' ').toLowerCase(), statusTone(t.status)) : '') },
          { label: 'Title', get: (t) => t.title },
          { label: 'Conditions', get: (t) => (t.conditions || []).join(', ') },
          { label: 'Enrolled', key: 'enrollment' },
          { label: 'Sponsor', key: 'sponsor' },
        ], d.trials) + basis(d);
    },
  });
})();
