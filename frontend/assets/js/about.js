/* About page: backers strip, live numbers, contact links and the lab form. */
(function () {
  const { api, esc, $, backersStrip, BACKERS_LINE, PROGRAM, LINKS, TOOL_COUNT } = SB;

  // ── Backers ───────────────────────────────────────────────────────────────
  $('#backers-strip').innerHTML = backersStrip({ line: true });
  $('#backers-strip-2').innerHTML = backersStrip({ line: false });
  $('#program-note').textContent =
    `${BACKERS_LINE} The programme runs ${PROGRAM.window}, with ${PROGRAM.demo_day}. `
    + 'It is an accelerator cohort and a university innovation centre. Neither is an investor '
    + 'in SmileBERTa, and neither endorses its results.';

  // ── Links ─────────────────────────────────────────────────────────────────
  // Set from the generated LINKS, so no page hardcodes a profile URL.
  SB.$$('[data-link]').forEach((a) => { a.href = LINKS[a.dataset.link] || '#'; });
  $('#program-name').textContent = PROGRAM.name + '.';

  const contacts = [
    ['Email', 'mailto:' + LINKS.email],
    ['GitHub', LINKS.github],
    ['Hugging Face', LINKS.huggingface],
  ];
  // LINKEDIN_URL is null until there is a profile to point at. A dead or
  // guessed link is worse than no link.
  if (LINKS.linkedin) contacts.push(['LinkedIn', LINKS.linkedin]);
  $('#contact-links').innerHTML = contacts.map(([label, href]) => {
    const external = !href.startsWith('mailto:');
    return `<a class="btn" href="${esc(href)}"${external ? ' target="_blank" rel="noopener"' : ''}>${esc(label)}</a>`;
  }).join('');

  // ── What is in the toolkit ────────────────────────────────────────────────
  // Counted from the registry, so a new tool shows up here without an edit.
  const byCat = {};
  SB.TOOLS.forEach((t) => { byCat[t.category] = (byCat[t.category] || 0) + 1; });
  $('#cat-breakdown').innerHTML = SB.TOOL_CATEGORIES
    .filter((c) => byCat[c])
    .map((c) => `<div class="cat-row"><span class="c">${esc(c)}</span>`
      + `<span class="n">${byCat[c]} tool${byCat[c] === 1 ? '' : 's'}</span></div>`)
    .join('') + `<div class="cat-row"><span class="c"><b>Total</b></span>`
      + `<span class="n">${SB.TOOL_COUNT}</span></div>`;

  // ── Live numbers ──────────────────────────────────────────────────────────
  // The server omits a count rather than returning a small or zero one, so
  // whatever arrives is worth showing. Tool count is local and always shown.
  const fmtNum = (n) => Number(n).toLocaleString('en-US');

  function renderStats(data) {
    const c = (data && data.corpus) || {};
    const live = (data && data.live) || {};
    const cards = [];

    cards.push([fmtNum(TOOL_COUNT), 'Tools, all free to use today']);
    if (c.complexes) cards.push([fmtNum(c.complexes), 'Protein–ligand crystal structures behind the pharmacophore models']);
    if (c.labelled_atoms) cards.push([fmtNum(c.labelled_atoms), 'Ligand atoms labelled from measured geometry']);
    if (c.proteins) cards.push([fmtNum(c.proteins), 'Distinct proteins in the training corpus']);
    if (c.ligands) cards.push([fmtNum(c.ligands), 'Distinct ligands in the training corpus']);
    if (live.accounts) cards.push([fmtNum(live.accounts), 'Registered accounts']);
    if (live.saved_items) cards.push([fmtNum(live.saved_items), 'Molecules, runs and structures saved by users']);

    $('#stat-grid').innerHTML = cards.map(([n, l]) =>
      `<div><div class="n grad-text">${esc(n)}</div><div class="l">${esc(l)}</div></div>`).join('');

    const note = [];
    note.push('Corpus figures are read from the build manifest, not typed in.');
    if (!live.accounts && !live.saved_items) {
      note.push('Usage numbers are left out while they are small. A flattering fraction is not a number.');
    }
    $('#stat-note').textContent = note.join(' ');
  }

  // Render immediately with what is known locally, so the section is never
  // empty while the API wakes up, then fill in whatever the server adds.
  renderStats(null);
  api('/stats/public').then(renderStats).catch(() => { /* local numbers stand */ });

  // ── Lab inquiry form ──────────────────────────────────────────────────────
  const form = $('#lab-form');
  const result = $('#lf-result');
  const sendBtn = $('#lf-send');

  function show(kind, html) {
    result.className = kind === 'ok' ? 'notice ok' : 'notice err';
    result.innerHTML = html;
    result.hidden = false;
    result.classList.remove('hidden');
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = {
      name: $('#lf-name').value.trim(),
      email: $('#lf-email').value.trim(),
      institution: $('#lf-inst').value.trim(),
      group_size: $('#lf-size').value,
      message: $('#lf-msg').value.trim(),
      source: 'about',
    };
    if (!payload.name || !payload.email) {
      show('err', 'Please give a name and an email address.');
      return;
    }
    sendBtn.disabled = true;
    const label = sendBtn.textContent;
    sendBtn.textContent = 'Sending…';
    try {
      await api('/lab-inquiry', { body: payload, auth: false });
      form.classList.add('hidden');
      show('ok', '<b>Thanks, that is received.</b><div style="margin-top:6px">'
        + 'I read these myself and will reply to ' + esc(payload.email) + '.</div>');
    } catch (err) {
      // The address is in the message so the lead is not lost to an outage.
      show('err', '<b>That did not send.</b><div style="margin-top:6px">'
        + esc(String(err.message || err)) + ' You can email me directly at '
        + `<a href="mailto:${esc(LINKS.email)}">${esc(LINKS.email)}</a>.</div>`);
      sendBtn.disabled = false;
      sendBtn.textContent = label;
    }
  });
}());
