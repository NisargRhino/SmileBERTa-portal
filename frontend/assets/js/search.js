/* Fingerprint similarity and SMARTS substructure search. */
(function () {
  const { api, esc, $, $$, toast, reportError } = SB;
  let mode = 'similar';

  function msg(kind, text) {
    const el = $('#sr-msg');
    el.className = kind === 'err' ? 'notice err' : 'notice info';
    el.textContent = text;
    el.classList.remove('hidden');
  }
  function clearMsg() { $('#sr-msg').classList.add('hidden'); }

  function setMode(next) {
    mode = next;
    $$('[data-mode]').forEach((b) => b.classList.toggle('active', b.dataset.mode === next));
    $('#pane-similar').hidden = next !== 'similar';
    $('#pane-substructure').hidden = next !== 'substructure';
  }

  // Each card is drawn after it is in the DOM, so a slow WASM depiction never
  // holds up the list of results.
  async function drawAll(hits) {
    for (let i = 0; i < hits.length; i += 1) {
      const el = document.getElementById('pic-' + i);
      if (!el) continue;
      try {
        el.innerHTML = await SB.depictSVG(hits[i].smiles, { width: 180, height: 130 });
      } catch (e) {
        el.innerHTML = '<span class="muted" style="font-size:.7rem">no preview</span>';
      }
    }
  }

  function render(d, kind) {
    const hits = d.hits || [];
    $('#sr-count').textContent = hits.length
      ? `${hits.length} of ${d.searched.toLocaleString()} searched`
      : `nothing matched in ${d.searched.toLocaleString()} structures`;

    $('#sr-hits').innerHTML = hits.length ? hits.map((h, i) => `
      <div class="hit-card">
        <div class="pic" id="pic-${i}"><span class="muted" style="font-size:.7rem">drawing…</span></div>
        ${kind === 'similar'
          ? `<div class="sim">${h.similarity} similarity</div>`
          : `<div class="sim">${h.matches} match${h.matches === 1 ? '' : 'es'}</div>`}
        ${h.name ? `<div class="cls">${esc(String(h.name).replace(/[[\]']/g, ''))}</div>` : ''}
        <div class="smi">${esc(h.smiles)}</div>
        <div class="acts">
          <button class="btn btn-sm" data-copy="${esc(h.smiles)}">Copy</button>
          <a class="btn btn-sm" href="admet?smiles=${encodeURIComponent(h.smiles)}">ADMET</a>
        </div>
      </div>`).join('')
      : '<p class="muted" style="font-size:.86rem;margin:0">Nothing matched. Try a lower similarity threshold or a broader pattern.</p>';

    $('#sr-results').classList.remove('hidden');
    $$('#sr-hits [data-copy]').forEach((b) =>
      b.addEventListener('click', () => SB.copy(b.dataset.copy)));
    drawAll(hits);
  }

  async function run() {
    clearMsg();
    try {
      if (mode === 'similar') {
        const smiles = $('#sr-smiles').value.trim();
        if (!smiles) { msg('err', 'Type or pick a SMILES string.'); return; }
        msg('info', 'Searching…');
        const d = await api('/search/similar', {
          body: { smiles, threshold: Number($('#sr-thresh').value) || 0.3,
                  top: Number($('#sr-top').value) || 20 },
          timeout: 120000,
        });
        clearMsg();
        render(d, 'similar');
      } else {
        const smarts = $('#sr-smarts').value.trim();
        if (!smarts) { msg('err', 'Type or pick a SMARTS pattern.'); return; }
        msg('info', 'Searching…');
        const d = await api('/search/substructure', { body: { smarts }, timeout: 120000 });
        clearMsg();
        render(d, 'substructure');
      }
    } catch (e) {
      await reportError(e);
      msg('err', e.message || 'Search failed.');
    }
  }

  $$('[data-mode]').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('#sr-go').addEventListener('click', run);
  $('#sr-smiles').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });
  $('#sr-smarts').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });
  $$('[data-ex]').forEach((b) => b.addEventListener('click', () => {
    $('#sr-smiles').value = b.dataset.ex; run();
  }));
  $$('[data-sx]').forEach((b) => b.addEventListener('click', () => {
    $('#sr-smarts').value = b.dataset.sx; run();
  }));

  const pre = SB.param('smiles');
  if (pre) { $('#sr-smiles').value = pre; run(); }
}());
