/* Structural alerts with the offending substructure highlighted. */
(function () {
  const { api, esc, $, $$, toast, reportError } = SB;
  let current = null;

  const VERDICT_TEXT = {
    green: ['Nothing flagged', 'No structural alerts, and the tractability measures are in the usual ranges.'],
    amber: ['Worth a look', 'No hard alerts, but one or more measures sit outside the comfortable range.'],
    red: ['Flagged', 'One or more alerts fired, or a tractability measure is poor.'],
  };

  function msg(kind, text) {
    const el = $('#lia-msg');
    el.className = kind === 'err' ? 'notice err' : 'notice info';
    el.textContent = text;
    el.classList.remove('hidden');
  }
  function clearMsg() { $('#lia-msg').classList.add('hidden'); }

  // depictSVG highlights client-side through RDKit.js. The server fallback
  // cannot highlight, so a failed WASM load degrades to a plain structure
  // rather than to nothing.
  async function depict(smiles, highlight) {
    try {
      $('#lia-depict').innerHTML = await SB.depictSVG(smiles, {
        highlight: highlight && highlight.length ? highlight : null,
        width: 380, height: 300,
      });
    } catch (e) {
      $('#lia-depict').innerHTML = '<p class="muted" style="font-size:.85rem;margin:0">Could not draw this molecule.</p>';
    }
  }

  function render(d) {
    current = d;
    const [title, blurb] = VERDICT_TEXT[d.verdict];
    const detail = d.reasons.length ? d.reasons.join(' · ')
      : (d.cautions.length ? d.cautions.join(' · ') : blurb);
    $('#lia-verdict').innerHTML =
      `<div class="verdict ${esc(d.verdict)}"><span class="light"></span>
        <div><h3>${esc(title)}</h3><p>${esc(detail)}</p></div></div>`;

    const s = d.scores;
    const cells = [
      ['QED', s.qed], ['SA score', s.sa_score === null ? '–' : s.sa_score],
      ['MW', s.molecular_weight], ['cLogP', s.log_p], ['TPSA', s.tpsa],
      ['Rot. bonds', s.rotatable_bonds], ['HBD', s.hbd], ['HBA', s.hba],
    ];
    $('#lia-scores').innerHTML = cells.map(([k, v]) =>
      `<div><div class="k">${esc(k)}</div><div class="v">${esc(String(v))}</div></div>`).join('');
    $('#lia-sa-note').textContent = d.sa_available
      ? 'QED runs 0 to 1, higher is more drug-like. SA score runs 1 to 10, higher is harder to synthesise.'
      : 'QED runs 0 to 1, higher is more drug-like. Synthetic accessibility is unavailable in this build.';
    $('#lia-scores-panel').classList.remove('hidden');

    $('#lia-alert-count').textContent = d.alert_count
      ? `${d.alert_count} alert${d.alert_count === 1 ? '' : 's'}` : 'none';
    $('#lia-alerts').innerHTML = d.alerts.length
      ? d.alerts.map((a, i) => `
          <div class="alert-row" data-i="${i}">
            <span class="badge badge-amber">${esc(a.family)}</span>
            <span class="an">${esc(a.name)}${a.atoms.length ? '' : ' <span class="muted">(no atoms reported)</span>'}</span>
          </div>`).join('')
      : '<p class="muted" style="font-size:.85rem;margin:0">No PAINS, Brenk or NIH alerts matched.</p>';
    $('#lia-alerts-panel').classList.remove('hidden');

    $$('#lia-alerts .alert-row').forEach((row) => row.addEventListener('click', () => {
      const a = d.alerts[Number(row.dataset.i)];
      if (a && a.atoms.length) depict(d.smiles, a.atoms);
    }));

    depict(d.smiles, null);
  }

  async function check() {
    const smiles = $('#lia-smiles').value.trim();
    if (!smiles) { msg('err', 'Type or pick a SMILES string.'); return; }
    clearMsg();
    msg('info', 'Checking…');
    try {
      const d = await api('/liabilities', { body: { smiles }, timeout: 60000 });
      clearMsg();
      render(d);
    } catch (e) {
      await reportError(e);
      msg('err', e.message || 'Could not check that molecule.');
    }
  }

  $('#lia-go').addEventListener('click', check);
  $('#lia-smiles').addEventListener('keydown', (e) => { if (e.key === 'Enter') check(); });
  $$('[data-ex]').forEach((b) => b.addEventListener('click', () => {
    $('#lia-smiles').value = b.dataset.ex;
    check();
  }));
}());
