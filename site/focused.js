(() => {
  'use strict';
  const get = id => document.getElementById(id);
  const {results, methods, samples, demo, pairs} = JSON.parse(get('study').textContent);
  const fmt = value => value.toFixed(3);
  const sign = value => (value >= 0 ? '+' : '−') + fmt(Math.abs(value));
  const integer = value => value.toLocaleString('en-US');
  const escape = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  // File downloads also work in the offline copy via the embedded data URLs.
  if (/^https?:$/.test(location.protocol)) {
    document.querySelectorAll('[data-csv]').forEach(a => { a.href = './' + a.download; });
  }
  const example = get('example');
  example.innerHTML = demo.runs.map((r, i) => `<option value="${i}">${escape(r.query)}</option>`).join('');
  function explain() {
    const r = demo.runs[Number(example.value)];
    const changed = r.after <= 15;
    const why = changed
      ? 'The guide clears both evidence checks and beats guide 15. The new vector retrieves the chosen set.'
      : r.clues < 2 ? 'Repeating one word supplies only one clue. DIFF keeps the original set.'
      : 'Both clues match, but their combined information falls short of the query threshold. DIFF keeps the original set.';
    get('trace').innerHTML = `
      <div class="kicker">Guide 25 &nbsp; / &nbsp; ${changed ? 'Enters the set' : 'Stays outside'}</div>
      <div class="ranks">Rank ${r.before} <span>→</span> ${r.after}</div>
      <div class="chips" aria-label="Final guide numbers in rank order">${r.rows.map(i => `<span${i === demo.number ? ' class="new"' : ''}>${i}</span>`).join('')}</div>
      <dl><div><dt>Distinct clues</dt><dd>${r.clues} (minimum 2)</dd></div>
      <div><dt>Query information</dt><dd>${fmt(r.total)} / ${fmt(r.threshold)}</dd></div>
      <div><dt>Guide information</dt><dd>${fmt(r.matched)} / ${fmt(r.required)}</dd></div>
      <div><dt>Rotation from DIFF</dt><dd>${fmt(r.angle)}°</dd></div></dl>
      <p>${why}</p>`;
  }
  example.onchange = explain;
  explain();

  const split = get('stem-split');
  split.innerHTML = Object.entries(pairs).map(([key, s]) =>
    `<option value="${escape(key)}">${escape(s.label)}</option>`).join('');
  function compareStemming() {
    const {language, example: [word, stem], off, on, effect: e} = pairs[split.value];
    const metric = (label, field, delta, low, high) => `
      <div class="metric">
        <div class="metric-head"><b>${label}@15</b>
          <strong class="${delta < 0 ? 'decline' : 'gain'}">${sign(delta)} pp</strong></div>
        <div class="metric-values">${fmt(off[field])}% <span>→</span> ${fmt(on[field])}%</div>
        <div class="interval">95% interval for Δ &nbsp; ${sign(low)} to ${sign(high)} pp</div>
      </div>`;
    get('stem-example').innerHTML = `
      <div class="stem-word"><bdi>${escape(word)}</bdi> <span>→</span> <bdi>${escape(stem)}</bdi></div>
      <p class="small">Example from the ${escape(language[0].toUpperCase() + language.slice(1))} Snowball stemmer. The output is a matching key.</p>`;
    get('stem-result').innerHTML = `
      <div class="kicker">Stemming off → on</div>
      ${metric('Recall','R15_pct',e.dR_pp,e.recall_low,e.recall_high)}
      ${metric('Precision','P15_pct',e.dP_pp,e.precision_low,e.precision_high)}
      <p>With stemming, <b>${integer(e.wins)}</b> questions gained hits, <b>${integer(e.losses)}</b> lost hits and <b>${integer(e.ties)}</b> tied.</p>`;
  }
  split.onchange = compareStemming;
  compareStemming();
  get('stemming').hidden = false;

  const sample = get('sample'), sort = get('sort'), pass = get('pass'), board = get('board');
  let expanded = '';
  function detail(name, m) {
    const [family, description, file] = methods[name];
    return `<tr class="detail"><td colspan="7"><div class="explain">
      <div><b>${escape(family)}</b><p>${escape(description)}</p>
      <a href="@@SOURCE@@/${file}">View ${file.split('/').pop()} ↗</a></div>
      <div><b>95% paired intervals</b><p>Recall ${sign(m.recall_low)} to ${sign(m.recall_high)} pp<br>
      Precision ${sign(m.precision_low)} to ${sign(m.precision_high)} pp</p>
      <b>${integer(m.wins)} wins · ${integer(m.ties)} ties · ${integer(m.losses)} losses</b></div>
      <div><b>${integer(m.changed)} changed sets</b><p>${integer(m.restored)} restored hits · ${integer(m.new_hits)} new hits · ${integer(m.dropped)} dropped hits</p>
      ${integer(m.over_15)} rotations over 15° · ${integer(m.fallbacks)} projection fallbacks</div>
    </div></td></tr>`;
  }
  function draw() {
    const group = results[sample.value], key = sort.value;
    const rows = Object.entries(group).filter(([,m]) => !pass.checked || m.goal);
    if (key !== 'method') {
      rows.sort(([,a], [,b]) => (key === 'loss_pct' ? 1 : -1) * (a[key] - b[key]));
    }
    get('count').textContent = `${samples[sample.value]} · ${integer(group.DIFF.queries)} queries · ${rows.length} of ${Object.keys(group).length} configurations`;
    board.innerHTML = rows.map(([name, m]) => {
      const open = expanded === name;
      const cells = [
        ['Recall@15', fmt(m.R15_pct)+'%'], ['Precision@15', fmt(m.P15_pct)+'%'],
        ['Δ recall', sign(m.dR_pp)], ['Δ precision', sign(m.dP_pp)],
        ['Worse', fmt(m.loss_pct)+'%'], ['Losses', integer(m.losses)]
      ].map(([label, value]) => `<td data-col="${label}">${value}</td>`).join('');
      return `<tr class="result${name === 'Focused' ? ' focus' : ''}">
        <th scope="row"><button type="button" data-name="${escape(name)}" aria-expanded="${open}"><span aria-hidden="true">${open ? '−' : '+'}</span>${escape(name)}</button></th>
        ${cells}</tr>` + (open ? detail(name, m) : '');
    }).join('') || '<tr><td colspan="7" class="empty">No method meets all three thresholds here. Clear the filter to see all results.</td></tr>';
  }
  sample.onchange = sort.onchange = pass.onchange = () => { expanded = ''; draw(); };
  board.onclick = e => {
    const row = e.target.closest('tr.result');
    if (!row) return;
    const name = row.querySelector('button').dataset.name;
    expanded = expanded === name ? '' : name;
    draw();
    board.querySelector(`button[data-name="${name}"]`).focus({preventScroll:true});
  };
  draw();
})();
