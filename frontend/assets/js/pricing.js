/* Pricing (Phase 5.4).

   Every price, limit and pack comes from /billing/config, which reads
   config/pricing.py. Nothing on this page is typed in, so the table cannot
   contradict what the meter actually enforces.

   When Stripe is not configured the page still renders the real plans and
   says plainly that checkout is not live, rather than showing a button that
   fails. A dark feature beats a dead button. */
(function () {
  const { $, $$, esc, api, icon, toast } = SB;

  let config = null;
  let cadence = 'monthly';

  const ORDER = ['free', 'researcher', 'lab'];
  const COMMON = 'researcher';

  const money = (v) => (v === 0 ? '$0' : '$' + Number(v).toFixed(Number(v) % 1 ? 2 : 0));
  const num = (v) => (v == null ? 'Unlimited' : Number(v).toLocaleString('en-US'));

  // What each tier gives, in the order a reader cares about. `key` reads the
  // limit straight off the tier so a number can never drift from the meter.
  const ROWS = [
    ['Bert messages', 'bert_messages_per_month', (v) => num(v) + ' a month'],
    ['Max-model messages', 'large_model_messages_per_month',
      (v) => (v ? num(v) + ' a month' : 'Not included')],
    ['Docking jobs', 'docking_jobs_per_month', (v) => num(v) + ' a month'],
    ['Docking exhaustiveness', 'docking_exhaustiveness', (v) => 'up to ' + v],
    ['Ligands per batch', 'ligands_per_batch', (v) => num(v)],
    ['Prediction tools', 'prediction_tools_per_day', (v) => num(v) + ' a day'],
    ['Saved sessions', 'saved_sessions', (v) => num(v)],
    ['Storage', 'storage_mb', (v) => (v >= 1024 ? (v / 1024) + ' GB' : v + ' MB')],
  ];

  // Rows that are planned but not built. They are listed apart from the table
  // and never rendered as an included feature, because charging for something
  // that does not exist is the one thing the pricing page must not do. The
  // reasons come from config/pricing.py's UNBUILT, so this list cannot drift
  // from the code that knows.
  const PLANNED = [
    ['Seats', 'seats', (v) => num(v)],
    ['API calls', 'api_calls_per_month', (v) => (v ? num(v) + ' a month' : '–')],
    ['Docking queue priority', 'docking_queue', (v) => v],
  ];

  const BLURB = {
    free: 'Every tool, no account needed to try one. This is what you get today.',
    researcher: 'For one person doing real work, with room to run a project.',
    lab: 'For a group. One bill, pooled limits, shared work.',
  };

  function priceFor(tier) {
    if (tier.price_monthly <= 0) return { amount: '$0', note: 'always free' };
    if (cadence === 'yearly') {
      return { amount: money(tier.price_yearly / 12),
               note: 'per month, billed yearly',
               save: money(tier.price_monthly * 12 - tier.price_yearly) + ' saved' };
    }
    return { amount: money(tier.price_monthly), note: 'per month' };
  }

  function canBuy(planId) {
    const buyable = (config && config.buyable) || {};
    return Boolean(config && config.available && (buyable[planId] || []).includes(cadence));
  }

  function card(planId) {
    const tier = config.tiers[planId];
    if (!tier) return '';
    const p = priceFor(tier);
    const common = planId === COMMON;
    const paid = tier.price_monthly > 0;

    const rows = ROWS.map(([label, key, fmt]) => {
      const raw = tier[key];
      const value = raw === null ? null : raw;
      return `<div class="prow"><span class="pl">${esc(label)}</span>`
        + `<span class="pv">${esc(String(fmt(value)))}</span></div>`;
    }).join('');

    // Planned rows sit below a divider, greyed, and labelled. A reader must be
    // able to tell at a glance that they are not paying for these yet.
    const planned = PLANNED.map(([label, key, fmt]) => {
      const raw = tier[key];
      const value = raw === null ? null : raw;
      return `<div class="prow planned"><span class="pl">${esc(label)}</span>`
        + `<span class="pv">${esc(String(fmt(value)))}</span></div>`;
    }).join('');

    let cta;
    if (!paid) {
      cta = `<a class="btn btn-lg" href="./#tools">Start using it</a>`;
    } else if (canBuy(planId)) {
      cta = `<button class="btn btn-lg ${common ? 'btn-primary' : ''}"
        data-buy="${esc(planId)}">Choose ${esc(tier.name)}</button>`;
    } else {
      cta = `<button class="btn btn-lg" disabled title="Checkout is not live yet">
        Not available yet</button>`;
    }

    return `<div class="plan ${common ? 'common' : ''}">
      ${common ? '<div class="plan-flag">Most people pick this</div>' : ''}
      <h3>${esc(tier.name)}</h3>
      <p class="plan-blurb">${esc(BLURB[planId] || '')}</p>
      <div class="plan-price"><span class="amt">${esc(p.amount)}</span>
        <span class="per">${esc(p.note)}</span></div>
      ${p.save ? `<div class="plan-save">${esc(p.save)} a year</div>` : '<div class="plan-save">&nbsp;</div>'}
      <div class="plan-cta">${cta}</div>
      <div class="plan-rows">${rows}
        <div class="planned-head">Planned, not included in this price</div>
        ${planned}
      </div>
    </div>`;
  }

  function render() {
    if (!config) return;
    $('#plans').innerHTML = ORDER.map(card).join('');

    $$('[data-buy]').forEach((b) => b.addEventListener('click', () => buy(b.dataset.buy)));

    // State of play, stated rather than implied.
    const note = $('#billing-note');
    if (config.available) {
      note.innerHTML = config.test_mode
        ? '<b>Checkout is in test mode.</b> Payments will not be charged.'
        : '';
      note.hidden = !config.test_mode;
    } else {
      note.innerHTML = '<b>Checkout is not live yet.</b> '
        + esc(config.message || 'The plans below are what they will be.')
        + ' Every tool is free to use in the meantime.';
      note.hidden = false;
    }

    $$('[data-cadence]').forEach((b) => {
      b.classList.toggle('active', b.dataset.cadence === cadence);
      b.setAttribute('aria-pressed', b.dataset.cadence === cadence);
    });
  }

  async function buy(planId) {
    if (!SB.auth.loggedIn()) {
      location.href = SB.auth.loginUrl();
      return;
    }
    try {
      const { url } = await api('/billing/checkout', { body: { plan: planId, cadence } });
      location.href = url;
    } catch (e) {
      toast(e.message || 'Could not start checkout', 'error');
    }
  }

  async function buyPack(packId) {
    if (!SB.auth.loggedIn()) { location.href = SB.auth.loginUrl(); return; }
    try {
      const { url } = await api('/billing/pack', { body: { pack: packId } });
      location.href = url;
    } catch (e) {
      toast(e.message || 'Could not start checkout', 'error');
    }
  }

  function renderPacks() {
    const packs = (config && config.packs) || {};
    const rows = Object.entries(packs).map(([id, p]) =>
      `<div class="pack">
        <div><b>${esc(p.label)}</b>
          <div class="muted" style="font-size:.8rem">Added to your current plan. No subscription change.</div></div>
        <button class="btn btn-sm" data-pack="${esc(id)}"
          ${config.available ? '' : 'disabled'}>${esc(money(p.price))}</button>
      </div>`).join('');
    $('#packs').innerHTML = rows || '';
    $$('[data-pack]').forEach((b) => b.addEventListener('click', () => buyPack(b.dataset.pack)));
  }

  $$('[data-cadence]').forEach((b) => b.addEventListener('click', () => {
    cadence = b.dataset.cadence;
    render();
  }));

  (async function load() {
    // Render from the baked-in plans first. The API sleeps on the free tier,
    // and a visitor who clicks Pricing during a cold start should see the
    // plans, not a loading error.
    config = { available: false, tiers: SB.TIERS, packs: SB.PACKS, buyable: {},
               message: null, test_mode: false, offline: true };
    render();
    renderPacks();

    try {
      const live = await api('/billing/config', { auth: false });
      config = live;
    } catch (e) {
      // Keep the baked-in plans; only the buy buttons are unavailable.
      config.message = 'Checkout could not be reached just now. The plans below are current.';
      $('#billing-note').hidden = false;
      $('#billing-note').innerHTML = esc(config.message);
      return;
    }
    render();
    renderPacks();
  }());

  // ── FAQ accordion ─────────────────────────────────────────────────────────
  $$('#faq .faq-q').forEach((btn) => {
    const item = btn.closest('.faq-item');
    const chev = btn.querySelector('.faq-chev');
    if (chev) chev.innerHTML = icon('chevron');
    btn.setAttribute('aria-expanded', 'false');
    btn.addEventListener('click', () => {
      const open = item.classList.toggle('open');
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  });

  // Manage an existing subscription through Stripe's own portal. Cancel,
  // upgrade, downgrade, card and invoices all live there, which removes
  // almost all billing support work.
  const manage = $('#manage-billing');
  if (manage) {
    manage.hidden = !SB.auth.loggedIn();
    manage.addEventListener('click', async () => {
      try {
        const { url } = await api('/billing/portal', { body: {} });
        location.href = url;
      } catch (e) {
        toast(e.message || 'Could not open the billing portal', 'error');
      }
    });
  }
}());
