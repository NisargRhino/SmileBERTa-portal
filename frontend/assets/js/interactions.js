/* Interaction Fingerprint -- which residues a pose touches. */
(function () {
  const { esc } = window.SB;
  const { toolPage, stats, table, basis, pill } = window.SB.tk;

  function parseContacts(text) {
    // Accepts the JSON a docking run returns, or a simple
    // "RESIDUE  type" line format for people typing it by hand.
    const trimmed = text.trim();
    if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
      const parsed = JSON.parse(trimmed);
      return Array.isArray(parsed) ? parsed : (parsed.contacts || []);
    }
    return trimmed.split('\n').map((line) => {
      const parts = line.trim().split(/[\s,;]+/);
      if (!parts[0]) return null;
      return { residue: parts[0], type: parts[1] || 'hydrophobic' };
    }).filter(Boolean);
  }

  function resList(label, names, tone) {
    if (!names || !names.length) return '';
    return `<div style="margin-bottom:10px"><label class="label">${esc(label)} (${names.length})</label>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px">${
        names.map((n) => pill(n, tone)).join('')}</div></div>`;
  }

  function renderComparison(d) {
    const pct = d.tanimoto == null ? null : Math.round(d.tanimoto * 100) + '%';
    return stats([
      ['Tanimoto', d.tanimoto == null ? null : d.tanimoto.toFixed(3)],
      ['Agreement', pct],
      ['Bits in both', d.shared],
      ['Bits in either', d.either],
    ]) + `<div class="panel" style="margin-bottom:16px"><div class="panel-body">
        ${resList('Residues both poses touch', d.shared_residues, 'good')}
        ${resList('Only the first pose', d.residues_only_first, 'warn')}
        ${resList('Only the second pose', d.residues_only_second, 'warn')}
        <p class="tk-note">Both fingerprints were built over the same
          ${esc(String((d.residue_order || []).length))} residues, so the bits
          line up position by position. A pose that touches nothing the other
          does scores zero without either pose being wrong.</p>
      </div></div>` + basis(d);
  }

  toolPage({
    endpoint: '/interactions',
    submit: 'Build fingerprint',
    fields: [{
      id: 'contacts', label: 'Contacts from a docking run', type: 'textarea', rows: 8,
      value: 'MET793 hbond\nLEU718 hydrophobic\nTHR790 hbond\nPHE723 aromatic\nLYS745 salt',
      hint: 'Paste the contact list a docking run returns as JSON, or one '
          + '"RESIDUE type" per line. Types: hbond, hydrophobic, aromatic, salt.',
    }, {
      id: 'compare', label: 'Second pose to compare against (optional)',
      type: 'textarea', rows: 6, value: '',
      hint: 'Fill this in to compare two poses: a predicted contact set '
          + 'against an observed one, or two poses of the same ligand. Both '
          + 'fingerprints get built over the same residue list, which is the '
          + 'only way the bits line up.',
    }],
    payload: (v) => {
      const p = { contacts: parseContacts(v.contacts) };
      const second = (v.compare || '').trim();
      if (second) p.compare_to = parseContacts(second);
      return p;
    },
    render(d) {
      if (d.residue_order) return renderComparison(d);
      const rows = d.residues || d.rows || [];
      // Keys are the ones tools_chem actually returns: residues, bits,
      // length, interacting_residues, types. An earlier draft of this page
      // read a `bitstring` field that has never existed, so the fingerprint
      // panel would simply not have rendered.
      // `bits` comes back as a bit *string* ("001000010000"), not an array.
      // Calling .filter on it throws, so it is normalised to characters
      // first; a live call is what caught this, not the unit tests.
      const bitstr = typeof d.bits === 'string' ? d.bits : (d.bits || []).join('');
      const set = bitstr ? bitstr.split('').filter((c) => c === '1').length : null;
      return stats([
        ['Residues contacted', d.interacting_residues !== undefined
          ? d.interacting_residues : rows.length],
        ['Bits set', set],
        ['Fingerprint length', d.length !== undefined ? d.length : null],
        ['Interaction types', (d.types || []).length || null],
      ]) + (bitstr ? `<div class="panel" style="margin-bottom:16px"><div class="panel-body">
          <label class="label">Fingerprint, ${esc(String(d.length))} bits</label>
          <div style="font-family:var(--mono);font-size:.72rem;word-break:break-all;color:var(--muted)">${esc(bitstr)}</div>
          <p class="tk-note">Bit order follows the residue order below. Two
            fingerprints are comparable position by position only when both
            were built over the same residue list.</p>
        </div></div>` : '')
        + table([
          { label: 'Residue', key: 'residue', mono: true },
          { label: 'H-bond donor', html: true, get: (r) => (r.hbond_donor ? pill('yes', 'good') : '') },
          { label: 'H-bond acceptor', html: true, get: (r) => (r.hbond_acceptor ? pill('yes', 'good') : '') },
          { label: 'Hydrophobic', html: true, get: (r) => (r.hydrophobic ? pill('yes') : '') },
          { label: 'Aromatic', html: true, get: (r) => (r.aromatic ? pill('yes') : '') },
          { label: 'Cation', html: true, get: (r) => (r.cation ? pill('yes') : '') },
          { label: 'Anion', html: true, get: (r) => (r.anion ? pill('yes') : '') },
        ], rows) + basis(d);
    },
  });
})();
