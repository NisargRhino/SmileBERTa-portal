/* Shape Overlay -- Open3DAlign, for molecules with nothing in common. */
(function () {
  const { esc } = window.SB;
  const { toolPage, stats, basis, pill } = window.SB.tk;

  toolPage({
    endpoint: '/overlay',
    submit: 'Overlay',
    fields: [
      { id: 'reference', label: 'Reference molecule, as SMILES',
        value: 'c1ccc2[nH]ccc2c1' },
      { id: 'probe', label: 'Probe molecule, as SMILES',
        value: 'C1CCNCC1',
        hint: 'Open3DAlign matches on MMFF94 atom types, not on a shared '
            + 'substructure, so these two need nothing in common.' },
    ],
    render(d) {
      const hop = d.scaffold_hop;
      const head = stats([
        ['Overlay score', d.score, 'unitless, rises with size'],
        ['RMSD', d.rmsd, 'Å'],
        ['Shared MCS atoms', d.shared_mcs_atoms],
        ['Reference heavy atoms', d.reference_heavy_atoms],
        ['Probe heavy atoms', d.probe_heavy_atoms],
      ]);
      // None means the MCS search did not finish. It must not read as "no".
      const verdict = hop === null
        ? `<div class="notice warn" style="margin:0 0 16px">The common-substructure
             search did not complete, so whether this is a scaffold hop is
             unknown, which is not the same as no.</div>`
        : hop
        ? `<div class="notice info" style="margin:0 0 16px"><strong>Scaffold hop.</strong>
             These two share less than half of the smaller molecule, so a
             fingerprint would call them unrelated, and they still overlay.</div>`
        : `<div class="notice" style="margin:0 0 16px">Not a scaffold hop: these
             two already share most of the smaller structure.</div>`;
      return verdict + head + `
        <div class="panel"><div class="panel-body">
          <label class="label">Aligned probe pose (SDF)</label>
          <textarea class="input" rows="8" readonly
            style="font-family:var(--mono);font-size:.68rem">${esc(d.aligned_pose_sdf || '')}</textarea>
          <div class="row" style="margin-top:10px">
            <button class="btn btn-sm" id="ov-dl">Download SDF</button>
          </div>
        </div></div>` + basis(d);
    },
    afterRender(d, out) {
      const btn = out.querySelector('#ov-dl');
      btn && btn.addEventListener('click', () =>
        window.SB.download('overlay.sdf', d.aligned_pose_sdf, 'chemical/x-mdl-sdfile'));
    },
  });
})();
