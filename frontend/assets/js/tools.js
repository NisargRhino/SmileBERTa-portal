/* Tool discovery: fuzzy search, category filters and tier gating. */
(function () {
  const { TOOLS, TOOL_CATEGORIES, TIERS, icon, esc, $, $$ } = SB;
  let cat = 'all';
  let query = '';

  const CATEGORY_LABEL = {
    all: 'All', predict: 'Predict', dock: 'Dock', build: 'Build',
    analyze: 'Analyze', search: 'Search', prepare: 'Prepare',
  };

  // Tier order decides what counts as locked. A tool gated above the viewer's
  // plan is shown with what unlocks it, never hidden: a free user should be
  // able to see the whole product and know the price of the rest.
  const TIER_RANK = { free: 0, researcher: 1, lab: 2 };

  // The plan lives on /usage, not on the auth token. The grid renders
  // immediately as Free and upgrades itself once the real plan arrives, so a
  // slow or cold API never leaves the page blank.
  let tier = 'free';

  async function loadTier() {
    if (!SB.auth.loggedIn()) return;
    try {
      const u = await SB.usageSummary();
      if (u && u.plan && u.plan !== tier) { tier = u.plan; render(); }
    } catch (e) { /* stay on free; the lock badge is advisory */ }
  }

  function haystack(t) {
    return [t.title, t.desc, t.long, t.category, (t.tags || []).join(' ')]
      .filter(Boolean).join(' ').toLowerCase();
  }

  // Subsequence match, so "conf gen" finds "Conformer Generator" and "plddt"
  // finds the AlphaFold entry through its tags.
  function matches(t, q) {
    if (!q) return true;
    const hay = haystack(t);
    if (hay.includes(q)) return true;
    return q.split(/\s+/).filter(Boolean).every((word) => hay.includes(word));
  }

  function highlight(text, q) {
    const safe = esc(text || '');
    if (!q) return safe;
    const words = q.split(/\s+/).filter((w) => w.length > 1);
    if (!words.length) return safe;
    const re = new RegExp('(' + words.map((w) =>
      w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'ig');
    return safe.replace(re, '<mark>$1</mark>');
  }

  function render() {
    const q = query.trim().toLowerCase();
    const rank = TIER_RANK[tier] === undefined ? 0 : TIER_RANK[tier];

    const shown = TOOLS.filter((t) =>
      (cat === 'all' || t.category === cat) && matches(t, q));

    $('#tk-count').textContent = shown.length === TOOLS.length
      ? `${TOOLS.length} tools`
      : `${shown.length} of ${TOOLS.length} tools`;

    $('#tk-grid').innerHTML = shown.map((t) => {
      const need = t.tier || 'free';
      const locked = (TIER_RANK[need] || 0) > rank;
      const plan = (TIERS && TIERS[need] && TIERS[need].name) || need;
      return `<a class="tk-card${locked ? ' locked' : ''}" href="${esc(t.href)}">
        ${locked ? `<span class="lock">${esc(plan)}</span>` : ''}
        <div class="tk-head">
          <div class="icon-tile">${icon(t.icon)}</div>
          <h3>${highlight(t.title, q)}</h3>
        </div>
        <p>${highlight(t.desc || '', q)}</p>
        <div class="tk-tags">${(t.tags || []).slice(0, 4)
          .map((g) => `<span>${highlight(g, q)}</span>`).join('')}</div>
      </a>`;
    }).join('');

    $('#tk-grid').classList.toggle('hidden', shown.length === 0);
    $('#tk-empty').classList.toggle('hidden', shown.length !== 0);
  }

  function renderCats() {
    const cats = ['all'].concat(TOOL_CATEGORIES);
    $('#tk-cats').innerHTML = cats.map((c) => {
      const n = c === 'all' ? TOOLS.length : TOOLS.filter((t) => t.category === c).length;
      return `<button class="chip${c === cat ? ' active' : ''}" data-cat="${esc(c)}">
        ${esc(CATEGORY_LABEL[c] || c)} <span class="muted">${n}</span></button>`;
    }).join('');
    $$('#tk-cats [data-cat]').forEach((b) => b.addEventListener('click', () => {
      cat = b.dataset.cat;
      renderCats();
      render();
      const u = new URL(location.href);
      if (cat === 'all') u.searchParams.delete('cat'); else u.searchParams.set('cat', cat);
      history.replaceState(null, '', u);
    }));
  }

  $('#tk-mag').innerHTML = icon('search');
  $('#tk-title').textContent = `${TOOLS.length} tools`;

  $('#tk-q').addEventListener('input', (e) => { query = e.target.value; render(); });
  $('#tk-clear').addEventListener('click', () => {
    query = ''; cat = 'all'; $('#tk-q').value = '';
    renderCats(); render();
  });

  // "/" focuses the search, the way a reader expects on a page that is a list.
  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (e.key === '/' && tag !== 'input' && tag !== 'textarea' && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      $('#tk-q').focus();
    }
    if (e.key === 'Escape' && document.activeElement === $('#tk-q')) {
      $('#tk-q').value = ''; query = ''; render(); $('#tk-q').blur();
    }
  });

  const startCat = SB.param('cat');
  if (startCat && TOOL_CATEGORIES.indexOf(startCat) !== -1) cat = startCat;
  const startQ = SB.param('q');
  if (startQ) { query = startQ; $('#tk-q').value = startQ; }

  renderCats();
  render();
  loadTier();
}());
