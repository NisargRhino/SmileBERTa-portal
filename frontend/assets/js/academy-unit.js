/* One Academy unit: the lesson, an embedded tool, and the check. */
(function () {
  const { api, esc, $, $$, toast, reportError } = SB;
  const course = SB.param('course');
  const unit = SB.param('unit');
  let data = null;

  // A small Markdown renderer. The content is ours, from version-controlled
  // files, so this handles the subset those files use rather than trying to
  // be a general parser. Everything is escaped before any tag is added.
  function md(src) {
    const lines = esc(src).split('\n');
    const out = [];
    let i = 0;

    const inline = (t) => t
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<em>$2</em>')
      .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');

    while (i < lines.length) {
      const line = lines[i];

      if (!line.trim()) { i += 1; continue; }

      // Fenced block
      if (line.trim().startsWith('```')) {
        const buf = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith('```')) { buf.push(lines[i]); i += 1; }
        i += 1;
        out.push('<pre><code>' + buf.join('\n') + '</code></pre>');
        continue;
      }

      // Table: a header row followed by a separator of dashes and pipes
      if (line.includes('|') && (lines[i + 1] || '').match(/^\s*\|?[\s:|-]+\|[\s:|-]*$/)) {
        const cells = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const head = cells(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|')) { rows.push(cells(lines[i])); i += 1; }
        out.push('<table><thead><tr>' + head.map((c) => `<th>${inline(c)}</th>`).join('')
          + '</tr></thead><tbody>'
          + rows.map((r) => '<tr>' + r.map((c) => `<td>${inline(c)}</td>`).join('') + '</tr>').join('')
          + '</tbody></table>');
        continue;
      }

      const h = line.match(/^(#{2,4})\s+(.*)$/);
      if (h) { out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); i += 1; continue; }

      if (line.startsWith('&gt; ')) {
        const buf = [];
        while (i < lines.length && lines[i].startsWith('&gt; ')) { buf.push(lines[i].slice(5)); i += 1; }
        out.push(`<blockquote>${inline(buf.join(' '))}</blockquote>`);
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const buf = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          buf.push(lines[i].replace(/^\s*[-*]\s+/, '')); i += 1;
        }
        out.push('<ul>' + buf.map((b) => `<li>${inline(b)}</li>`).join('') + '</ul>');
        continue;
      }

      if (/^\s{4,}\S/.test(line)) {
        const buf = [];
        while (i < lines.length && (/^\s{4,}\S/.test(lines[i]) || !lines[i].trim())) {
          if (!lines[i].trim() && !/^\s{4,}\S/.test(lines[i + 1] || '')) break;
          buf.push(lines[i].replace(/^ {4}/, '')); i += 1;
        }
        out.push('<pre><code>' + buf.join('\n') + '</code></pre>');
        continue;
      }

      const buf = [];
      while (i < lines.length && lines[i].trim() && !/^(#{2,4}\s|\s*[-*]\s|&gt; |```)/.test(lines[i])
             && !(lines[i].includes('|') && (lines[i + 1] || '').match(/^\s*\|?[\s:|-]+\|/))) {
        buf.push(lines[i]); i += 1;
      }
      if (buf.length) out.push(`<p>${inline(buf.join(' '))}</p>`);
    }
    return out.join('\n');
  }

  function renderQuestions(questions) {
    $('#unit-questions').innerHTML = questions.map((q, i) => {
      if (q.kind === 'practical') {
        return `<div class="q-card practical" data-i="${i}">
          <div class="tag">Practical – run the tool</div>
          <div class="qt">${esc(q.q)}</div>
          <label class="field" style="max-width:260px;margin:0">
            <input class="input" type="text" inputmode="decimal" data-practical="${i}"
                   placeholder="your value${q.units_label || q.unit ? ' in ' + esc(q.units_label || q.unit) : ''}">
          </label>
        </div>`;
      }
      return `<div class="q-card" data-i="${i}">
        <div class="qt">${i + 1}. ${esc(q.q)}</div>
        ${q.options.map((o, j) => `<label class="opt" data-opt="${i}-${j}">
          <input type="radio" name="q${i}" value="${j}"><span>${esc(o)}</span></label>`).join('')}
      </div>`;
    }).join('');
  }

  function collect() {
    const answers = {};
    (data.questions || []).forEach((q, i) => {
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
    r.results.forEach((item) => {
      const card = $(`.q-card[data-i="${item.index}"]`);
      if (!card) return;
      const q = data.questions[item.index];
      if (q.kind !== 'practical' && typeof item.answer === 'number') {
        const correctEl = card.querySelector(`[data-opt="${item.index}-${item.answer}"]`);
        if (correctEl) correctEl.classList.add('right');
        const picked = card.querySelector('input:checked');
        if (picked && Number(picked.value) !== item.answer) {
          picked.closest('.opt').classList.add('wrong');
        }
      } else if (q.kind === 'practical') {
        const inp = card.querySelector('[data-practical]');
        if (inp) inp.classList.add(item.correct ? 'right' : 'wrong');
      }
      if (!card.querySelector('.why')) {
        const why = document.createElement('div');
        why.className = 'why';
        // "Not quite" would be wrong when the number was right and only the
        // run is missing, which is the one case a practical item can fail on
        // without the answer being wrong.
        why.innerHTML = (item.correct ? '<strong style="color:var(--green)">Correct.</strong> '
          : item.needs_run ? '<strong style="color:var(--amber,#f59e0b)">Run it first.</strong> '
          : '<strong style="color:var(--red,#ef4444)">Not quite.</strong> ')
          + esc(item.why || '')
          + (item.expected ? ` <span class="muted">Expected around ${esc(item.expected)}.</span>` : '');
        card.appendChild(why);
      }
    });
    $('#unit-score').innerHTML = `<strong>${r.correct} of ${r.total}</strong> `
      + `<span class="muted">(${r.percent}%)</span>`;
    $('#unit-retry').classList.remove('hidden');
    $('#unit-submit').classList.add('hidden');
  }

  async function submit() {
    const answers = collect();
    if (!Object.keys(answers).length) { toast('Answer at least one question first', 'error'); return; }
    try {
      const r = await api(`/academy/${encodeURIComponent(course)}/${encodeURIComponent(unit)}/check`,
                          { body: { answers } });
      showResults(r);
    } catch (e) {
      await reportError(e);
      toast(e.message || 'Could not check your answers', 'error');
    }
  }

  async function load() {
    if (!course || !unit) { location.href = 'academy'; return; }
    try {
      data = await api(`/academy/${encodeURIComponent(course)}/${encodeURIComponent(unit)}`);
    } catch (e) {
      if (/plan|unlock|free/i.test(e.message || '')) {
        $('#unit-locked').classList.remove('hidden');
        return;
      }
      await reportError(e);
      $('#unit-locked').classList.remove('hidden');
      return;
    }

    $('#unit-main').classList.remove('hidden');
    document.title = `${data.title} | SmileBERTa Academy`;
    $('#crumb-course').textContent = data.course.title;
    $('#crumb-course').href = 'academy';
    $('#crumb-unit').textContent = data.title;
    $('#unit-title').textContent = data.title;
    $('#unit-summary').textContent = data.summary;
    $('#unit-pos').textContent = `Unit ${data.index + 1} of ${data.total}`;
    $('#unit-mins').textContent = `${data.minutes} min`;
    $('#unit-bar').style.width = Math.round(100 * (data.index + 1) / data.total) + '%';
    $('#unit-body').innerHTML = md(data.body);

    if (data.tool) {
      const tool = (SB.TOOLS || []).find((t) => t.href === data.tool || t.id === data.tool);
      $('#unit-tool-text').textContent = tool
        ? `This unit uses ${tool.title}. Open it and try the example before moving on.`
        : 'Open the tool and try the example before moving on.';
      const href = data.tool + (data.tool_input ? '?smiles=' + encodeURIComponent(data.tool_input) : '');
      $('#unit-tool-link').href = href;
      $('#unit-tool-link').textContent = tool ? `Open ${tool.title}` : 'Open the tool';
      $('#unit-tool').classList.remove('hidden');
    }

    if ((data.questions || []).length) {
      renderQuestions(data.questions);
      $('#unit-check').classList.remove('hidden');
    }

    if (data.prev) {
      const a = $('#unit-prev');
      a.href = `academy-unit?course=${encodeURIComponent(course)}&unit=${encodeURIComponent(data.prev)}`;
      a.classList.remove('hidden');
    }
    if (data.next) {
      const a = $('#unit-next');
      a.href = `academy-unit?course=${encodeURIComponent(course)}&unit=${encodeURIComponent(data.next)}`;
      a.classList.remove('hidden');
    } else {
      const a = $('#unit-mastery');
      a.href = `academy-mastery?course=${encodeURIComponent(course)}`;
      a.classList.remove('hidden');
    }
  }

  $('#unit-submit').addEventListener('click', submit);
  $('#unit-retry').addEventListener('click', () => {
    renderQuestions(data.questions);
    $('#unit-score').textContent = '';
    $('#unit-retry').classList.add('hidden');
    $('#unit-submit').classList.remove('hidden');
  });

  load();
}());
