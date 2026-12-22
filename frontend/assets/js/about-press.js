/* Press kit: copy buttons, live facts, word counts on the two bios. */
(function () {
  const { api, esc, $, $$, toast, LOGO, backersStrip, BACKERS_LINE, PROGRAM, LINKS, TOOL_COUNT } = SB;

  $('#mark-slot').innerHTML = LOGO;
  $('#press-backers').innerHTML = backersStrip({ line: false });
  $('#press-program').textContent =
    `${BACKERS_LINE} The programme runs ${PROGRAM.window}, with ${PROGRAM.demo_day}.`;

  $('#press-contact').innerHTML = [
    ['Email', 'mailto:' + LINKS.email],
    ['GitHub', LINKS.github],
    ['Hugging Face', LINKS.huggingface],
  ].concat(LINKS.linkedin ? [['LinkedIn', LINKS.linkedin]] : [])
    .map(([label, href]) => {
      const external = !href.startsWith('mailto:');
      return `<a class="btn" href="${esc(href)}"${external ? ' target="_blank" rel="noopener"' : ''}>${esc(label)}</a>`;
    }).join('');

  // The bios are written to a word count, so the count is shown and measured
  // rather than asserted. A bio that drifts to 61 words should say so.
  function words(el) {
    return el.textContent.trim().split(/\s+/).filter(Boolean).length;
  }
  [['#k-bio50', 50], ['#k-bio150', 150]].forEach(([sel, target]) => {
    const n = words($(sel));
    $(sel + '-count').textContent = `${n} words, written to about ${target}.`;
  });

  $$('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const el = $(btn.dataset.copy);
      if (!el) return;
      try {
        await navigator.clipboard.writeText(el.textContent.trim());
        const was = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = was; }, 1400);
      } catch (e) {
        // Clipboard access is refused in some contexts; select it instead so
        // the text can still be copied by hand.
        const range = document.createRange();
        range.selectNodeContents(el);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        if (toast) toast('Selected. Press Cmd-C or Ctrl-C to copy.', 'info');
      }
    });
  });

  const fmtNum = (n) => Number(n).toLocaleString('en-US');

  function facts(data) {
    const c = (data && data.corpus) || {};
    const rows = [
      ['Founded', '2025, Atlanta, Georgia'],
      ['Tools', `${fmtNum(TOOL_COUNT)}, all free to use today`],
      ['Price', 'Free. Paid tiers are not live.'],
      ['Licence', 'Model weights released under MIT on Hugging Face'],
      ['Built on', 'RDKit, PyTorch, AutoDock Vina, Open Babel, 3Dmol.js, RCSB PDB'],
    ];
    if (c.complexes) {
      rows.splice(2, 0, ['Training corpus',
        `${fmtNum(c.complexes)} protein–ligand crystal structures, `
        + `${fmtNum(c.proteins)} proteins, ${fmtNum(c.ligands)} ligands`]);
    }
    if (c.labelled_atoms) {
      rows.splice(3, 0, ['Labelled atoms', fmtNum(c.labelled_atoms)]);
    }
    $('#k-facts').innerHTML = rows.map(([k, v]) =>
      `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('');
  }

  facts(null);
  api('/stats/public').then(facts).catch(() => { /* local facts stand */ });
}());
