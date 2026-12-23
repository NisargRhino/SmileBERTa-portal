/* Pocket Finder -- fpocket alpha spheres, ranked by druggability. */
(function () {
  const { esc, api } = window.SB;
  const { toolPage, stats, table, basis, pill } = window.SB.tk;

  function tone(v) { return v >= 0.5 ? 'good' : v >= 0.2 ? 'warn' : 'bad'; }

  toolPage({
    endpoint: '/pockets',
    submit: 'Find pockets',
    fields: [{
      id: 'pdb', label: 'Structure, as PDB text', type: 'textarea', rows: 8,
      placeholder: 'ATOM      1  N   MET A   1      ...',
      hint: 'Paste a PDB file, or fetch one with the Structure Finder first. '
          + 'Strip the ligand if you want an honest test of the method.',
    }],
    payload: (v) => ({ pdb: v.pdb, top: 8 }),
    empty: (d) => (d.found ? null
      : 'fpocket found no cavity above the alpha-sphere threshold in this structure.'),
    render(d) {
      const head = stats([
        ['Pockets found', d.found],
        ['Shown', d.reported],
        ['Below threshold', d.filtered_out],
      ]);
      return head + table([
        { label: 'Rank', html: true, get: (p) => pill('#' + p.rank) },
        { label: 'Druggability', html: true,
          get: (p) => (p.druggability === undefined ? '' : pill(p.druggability, tone(p.druggability))) },
        { label: 'Volume', mono: true, get: (p) => (p.volume_a3 ? p.volume_a3 + ' Å³' : null) },
        { label: 'Spheres', key: 'alpha_spheres', mono: true },
        { label: 'Centre (x, y, z)', mono: true,
          get: (p) => (p.center ? `${p.center.x}, ${p.center.y}, ${p.center.z}` : null) },
        { label: 'Box', mono: true,
          get: (p) => (p.suggested_box ? `${p.suggested_box.size_x} × ${p.suggested_box.size_y} × ${p.suggested_box.size_z}` : null) },
        { label: 'Lining residues', get: (p) => (p.lining_residues || [])
            .slice(0, 6).map((r) => `${r.residue}${r.number || ''}`).join(' ') },
      ], d.pockets, { note: 'Sorted by druggability, not by size. The largest pocket is frequently not the active site, so check the lining residues against what you expect.' })
        + basis(d);
    },
    onReady({ say }) {
      // Ask before offering the tool: an image built without the binary
      // should say so up front rather than failing on submit.
      api('/pockets/status', { method: 'GET' }).then((s) => {
        if (!s.available) say(esc(s.message), 'warn');
      }).catch(() => {});
    },
  });
})();
