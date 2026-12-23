/* Structure Finder -- experimental PDB entries for a UniProt accession. */
(function () {
  const { esc } = window.SB;
  const { toolPage, stats, table, basis, pill, link } = window.SB.tk;

  // The experimental method, in the form a reader scans for. The full PDB
  // strings are shouted and long ("X-RAY DIFFRACTION", "ELECTRON MICROSCOPY")
  // and wrap a letter per line in a narrow column.
  const METHODS = {
    'X-RAY DIFFRACTION': 'X-ray',
    'ELECTRON MICROSCOPY': 'cryo-EM',
    'SOLUTION NMR': 'NMR',
    'SOLID-STATE NMR': 'ssNMR',
    'NEUTRON DIFFRACTION': 'neutron',
    'ELECTRON CRYSTALLOGRAPHY': 'e-crystal',
    'FIBER DIFFRACTION': 'fibre',
    'SOLUTION SCATTERING': 'SAXS',
  };
  function shortMethod(method) {
    if (!method) return null;
    return method.split(',')
      .map((m) => METHODS[m.trim().toUpperCase()] || m.trim())
      .join(', ');
  }

  toolPage({
    endpoint: '/structures',
    submit: 'Find structures',
    fields: [{
      id: 'accession', label: 'UniProt accession', placeholder: 'P00533',
      hint: 'Docking into a predicted model when a crystal structure exists is '
          + 'a self-inflicted wound. This is the check that comes first.',
    }],
    payload: (v) => ({ accession: v.accession, limit: 20 }),
    empty: (d) => (d.found ? null : d.message),
    render(d) {
      const head = stats([
        ['Structures', d.count],
        ['With a drug-like ligand', d.with_ligand],
        ['Best resolution',
          d.structures.length && d.structures[0].resolution
            ? d.structures[0].resolution + ' Å' : null],
      ]);
      return head + table([
        { label: 'PDB', html: true, get: (s) => link(s.url, s.pdb_id) },
        { label: 'Resolution', mono: true, get: (s) => (s.resolution ? s.resolution + ' Å' : null) },
        // "X-RAY DIFFRACTION" in a narrow column wraps one letter per line.
        // The short form is what a reader scans for anyway.
        { label: 'Method', get: (s) => shortMethod(s.method) },
        { label: 'Ligands', html: true, get: (s) => {
            if (!s.ligands.length) return '<span class="muted">none</span>';
            // Each ligand is pilled on its own and only the drug-like ones
            // are highlighted: 1XKK carries lapatinib and a phosphate, and
            // colouring both alike would imply the phosphate mattered.
            const good = new Set(s.drug_like_ligands || []);
            return s.ligands.map((l) => pill(
              l.mw ? `${l.code} (${Math.round(l.mw)} Da)` : l.code,
              good.has(l.code) ? 'good' : '')).join(' ');
          } },
        { label: 'Drug-like?', html: true, get: (s) => (
            s.has_drug_like_ligand ? pill('yes', 'good') : pill('apo / buffer only')) },
        { label: 'Title', get: (s) => s.title },
        { label: 'Dock', html: true, get: (s) =>
            `<a href="docking?pdb=${encodeURIComponent(s.pdb_id)}">dock</a> &middot; ` +
            `<a href="pockets?pdb=${encodeURIComponent(s.pdb_id)}">pockets</a>` },
      ], d.structures, { note: 'Sorted by resolution. Structures with no resolution (NMR ensembles, some cryo-EM) sort last.' })
        + basis(d);
    },
  });
})();
