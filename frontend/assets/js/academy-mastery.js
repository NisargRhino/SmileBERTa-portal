/* The mastery test: every question in the course, graded on the server. */
(function () {
  const { api, esc, $, $$, toast, reportError } = SB;
  const course = SB.param('course');
  let data = null;

  function render() {
    $('#mt-questions').innerHTML = data.questions.map((q, i) => {
      if (q.kind === 'practical') {
        return `<div class="q-card practical" data-i="${i}">
          <div class="tag">Practical – run the tool</div>
          <div class="unit-tag">${esc(q.unit)}</div>
          <div class="qt">${i + 1}. ${esc(q.q)}</div>
          <label class="field" style="max-width:260px;margin:0">
            <input class="input" type="text" inputmode="decimal" data-practical="${i}"
                   placeholder="your value${q.units_label ? ' in ' + esc(q.units_label) : ''}">
          </label>
        </div>`;
      }
      return `<div class="q-card" data-i="${i}">
        <div class="unit-tag">${esc(q.unit)}</div>
        <div class="qt">${i + 1}. ${esc(q.q)}</div>
        ${q.options.map((o, j) => `<label class="opt" data-opt="${i}-${j}">
          <input type="radio" name="q${i}" value="${j}"><span>${esc(o)}</span></label>`).join('')}
      </div>`;
    }).join('');
    countAnswered();
    $$('#mt-questions input').forEach((el) => el.addEventListener('change', countAnswered));
    $$('#mt-questions input[type="text"]').forEach((el) => el.addEventListener('input', countAnswered));
  }

  function countAnswered() {
    const n = Object.keys(collect()).length;
    $('#mt-answered').textContent = `${n} of ${data.questions.length} answered`;
  }

  function collect() {
    const answers = {};
    data.questions.forEach((q, i) => {
      if (q.kind === 'practical') {
        const el = $(`[data-practical="${i}"]`);
        if (el && el.value.trim()) answers[i] = el.value.trim();
      } else {
        const picked = document.querySelector(`input[name="q${i}"]:checked`);
        if (picked) answers[i] = Number(picked.value);
      }
    });
    return answers;
  }

  function showResults(r) {
    const pass = r.passed;
    $('#mt-verdict').innerHTML = `<div class="verdict ${pass ? 'pass' : 'fail'}">
      <h2>${pass ? 'Passed' : 'Not yet'} – ${r.correct} of ${r.total} (${r.percent}%)</h2>
      <p>${pass
        ? 'Your certificate has been issued. The explanations below are still worth reading.'
        : `You need ${r.pass_mark}% to pass. Every question is explained below, and you can retake the test as many times as you like.`}</p>
    </div>`;

    r.results.forEach((item) => {
      const card = $(`.q-card[data-i="${item.index}"]`);
      if (!card) return;
      const q = data.questions[item.index];
      if (q.kind !== 'practical' && typeof item.answer === 'number') {
        const right = card.querySelector(`[data-opt="${item.index}-${item.answer}"]`);
        if (right) right.classList.add('right');
        const picked = card.querySelector('input:checked');
        if (picked && Number(picked.value) !== item.answer) picked.closest('.opt').classList.add('wrong');
      }
      if (!card.querySelector('.why')) {
        const why = document.createElement('div');
        why.className = 'why';
        why.innerHTML = (item.correct
          ? '<strong style="color:var(--green)">Correct.</strong> '
          : '<strong style="color:#ef4444">Not quite.</strong> ')
          + esc(item.why || '')
          + (item.expected ? ` <span class="muted">Expected around ${esc(item.expected)}.</span>` : '');
        card.appendChild(why);
      }
    });

    $('#mt-submit').classList.add('hidden');
    $('#mt-retry').classList.remove('hidden');
    if (r.certificate && r.certificate.code) {
      const a = $('#mt-cert');
      a.href = 'certificate?code=' + encodeURIComponent(r.certificate.code);
      a.classList.remove('hidden');
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function submit() {
    const answers = collect();
    const missing = data.questions.length - Object.keys(answers).length;
    if (missing > 0) {
      const ok = await SB.modal({
        title: 'Submit with unanswered questions?',
        body: `<p class="text-2">${missing} question${missing === 1 ? ' is' : 's are'} unanswered. `
              + 'They will be marked wrong. You can retake the test as often as you like.</p>',
        actions: [{ label: 'Keep working', value: false },
                  { label: 'Submit anyway', primary: true, value: true }],
      });
      if (!ok) return;
    }
    try {
      const r = await api(`/academy/${encodeURIComponent(course)}/mastery`, { body: { answers } });
      showResults(r);
    } catch (e) {
      await reportError(e);
      toast(e.message || 'Could not submit the test', 'error');
    }
  }

  async function load() {
    if (!course) { location.href = 'academy'; return; }
    if (!SB.auth.loggedIn()) { location.href = SB.auth.loginUrl(); return; }
    try {
      data = await api(`/academy/${encodeURIComponent(course)}/mastery`);
    } catch (e) {
      $('#mt-locked').classList.remove('hidden');
      return;
    }
    $('#mt-main').classList.remove('hidden');
    $('#mt-course').textContent = data.title;
    $('#mt-mark').textContent = data.pass_mark + '%';
    $('#mt-lead').textContent = `${data.questions.length} questions covering the whole course. `
      + 'Retakeable, and every answer is explained afterwards.';
    document.title = `Mastery test: ${data.title} | SmileBERTa`;
    render();
  }

  $('#mt-submit').addEventListener('click', submit);
  $('#mt-retry').addEventListener('click', () => {
    $('#mt-verdict').innerHTML = '';
    render();
    $('#mt-retry').classList.add('hidden');
    $('#mt-cert').classList.add('hidden');
    $('#mt-submit').classList.remove('hidden');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  load();
}());
