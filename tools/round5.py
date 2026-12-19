"""Generate a self-contained research page and direct Pages CSV from the verified release."""
import base64
import csv
import json
from pathlib import Path

DATA = Path('data/round-05')
SAMPLES = {
    'main': 'Main test', 'nfcorpus': 'NFCorpus', 'scifact': 'SciFact', 'arguana': 'ArguAna',
    'stress': 'Stress check', 'transfer': 'SCIDOCS', 'nf_pool': 'NFCorpus · pooled stress',
    'nfcorpus_dev': 'NFCorpus · dev', 'nfcorpus_train': 'NFCorpus · train',
    'scifact_train': 'SciFact · train',
}


def signed(x):
    return f'{x:+.3f}'.replace('-', '−')


def multilingual():
    directory = DATA.parent/'multilingual'
    manifest = json.loads((directory/'manifest.json').read_text())
    sets = manifest['sets']
    rows, links = {}, {}
    for name, artifact in [('multilingual', 'LQE_multilingual.csv'), ('stemming', 'LQE_stemming.csv')]:
        raw = (directory/(name+'.csv')).read_bytes()
        Path('docs', artifact).write_bytes(raw)
        links[name] = 'data:text/csv;charset=utf-8;base64,' + base64.b64encode(raw).decode()
        for row in csv.DictReader(raw.decode().splitlines()):
            key = (row.pop('sample'), row.pop('method', 'paired'))
            assert key not in rows
            rows[key] = {k: float(v) for k, v in row.items() if k != 'goal'}
    for row in csv.DictReader((directory/'mteb.csv').read_text().splitlines()):
        key = (row.pop('sample'), row.pop('method'))
        if key[0] == 'mteb':
            rows[key] = {k: float(v) for k, v in row.items() if k != 'goal'}
    assert len(rows) == 50
    result, pairs = [], {}
    examples = json.loads(Path('experiments/multilingual/stem_examples.json').read_text())
    assert set(examples) == {s['language'] for s in sets.values()}
    for sample in ['mteb', 'multilingual', *sorted(sets, key=lambda ds: (ds == 'norquad-ltg', sets[ds]['language']))]:
        a, b, effect = [rows[sample, key] for key in ('DIFF', 'Focused', 'paired')]
        if sample in sets:
            info = sets[sample]
            title = info['language'].title() + '<small>' + info['task'].removesuffix('Retrieval') + '</small>'
            attr = f' data-language="{info["language"]}"'
            docs = info['docs']
            language = info['language']
            unstemmed = rows[sample, 'No stemming']
            columns = ('R15_pct', 'P15_pct')
            for k, delta in zip(columns, ('dR_pp', 'dP_pp')):
                assert abs(b[k] - unstemmed[k] - effect[delta]) < 1.e-7
            assert effect['queries'] == info['queries'] == sum(effect[k] for k in ('wins', 'ties', 'losses'))
            pairs[sample] = dict(
                label=language.title() + ' · ' + info['task'].removesuffix('Retrieval'),
                language=language, example=examples[language],
                on={k: b[k] for k in columns}, off={k: unstemmed[k] for k in columns},
                effect=effect,
            )
        elif sample == 'mteb':
            title, attr = 'MTEB<small>Seven splits</small>', ''
            docs = sum(m['docs'] for ds, m in sets.items() if ds != 'norquad-ltg')
        else:
            title, attr = 'All eight<small>With LTG</small>', ''
            docs = sum(m['docs'] for m in sets.values())
        values = [
            ('Queries', f"{int(b['queries']):,}"), ('Passages', f"{docs:,}"),
            ('Recall@15', f"{a['R15_pct']:.3f} → {b['R15_pct']:.3f}%"),
            ('Δ recall', signed(b['dR_pp'])),
            ('Precision@15', f"{a['P15_pct']:.3f} → {b['P15_pct']:.3f}%"),
            ('Δ precision', signed(b['dP_pp'])),
            ('Losses', f"{int(b['losses']):,}"), ('Stem Δ recall', signed(effect['dR_pp'])),
        ]
        cells = ''.join(f'<td data-col="{col}" class="{"negative" if v.startswith("−") else ""}">{v}</td>'
                        for col, v in values)
        result.append(f'<tr{attr}><th scope="row">{title}</th>{cells}</tr>')
    return pairs, {'LANG_ROWS': ''.join(result), 'LANG_CSV': links['multilingual'],
                   'STEM_CSV': links['stemming']}


def build(repo):
    raw = (DATA/'results.csv').read_bytes()
    results = {k: {} for k in SAMPLES}
    for row in csv.DictReader(raw.decode().splitlines()):
        sample, method = row.pop('sample'), row.pop('method')
        record = {k: float(v) for k, v in row.items() if k != 'goal'}
        record['goal'] = row['goal'] == 'True'
        assert method not in results[sample]
        results[sample][method] = record
    main = results['main']
    assert [name for name, m in main.items() if m['goal']] == ['Focused']
    assert all(len(v) == (11 if k == 'transfer' else 17) for k, v in results.items())
    methods = json.loads(Path('site/methods5.json').read_text())
    assert set(methods) == set(main)
    # Fixed scale from 0 to 12.5 pp. The target line is exactly 40% across.
    chart = []
    for name in ('Evidence open', 'Two clues', 'Joint support', 'Focused', 'Split budget'):
        r = main[name]
        assert 0 < r['recall_low'] < r['dR_pp'] < r['recall_high'] < 12.5
        chart.append(f"""<div class="datum{' winner' if r['goal'] else ''}">
          <span>{name}</span><div class="rail" aria-hidden="true">
          <i style="left:{r['recall_low']*8:.3f}%;right:{100-r['recall_high']*8:.3f}%"></i>
          <b style="left:{r['dR_pp']*8:.3f}%"></b></div>
          <strong>{signed(r['dR_pp'])}</strong><span>{int(r['losses'])}</span></div>""")
    overview = []
    for sample in ('main','nfcorpus','scifact','arguana','stress','transfer'):
        ref, r = (results[sample][name] for name in ('DIFF','Focused'))
        columns = [
            ('Queries', f"{int(r['queries']):,}"),
            ('Recall@15', f"{ref['R15_pct']:.3f} → {r['R15_pct']:.3f}%"),
            ('Δ recall', signed(r['dR_pp'])),
            ('Precision@15', f"{ref['P15_pct']:.3f} → {r['P15_pct']:.3f}%"),
            ('Δ precision', signed(r['dP_pp'])),
            ('Wins / losses', f"{int(r['wins'])} / {int(r['losses'])}"),
            ('Worse', f"{r['loss_pct']:.3f}%"),
        ]
        cells = ''.join(f'<td data-col="{col}">{val}</td>' for col, val in columns)
        overview.append(f'<tr><th scope="row">{SAMPLES[sample]}</th>{cells}</tr>')
    options = ''.join(f'<option value="{k}">{label}</option>' for k, label in SAMPLES.items())
    pairs, language_markup = multilingual()
    data = dict(results=results, methods=methods, samples=SAMPLES, pairs=pairs,
                demo=json.loads((DATA/'demo.json').read_text()))
    chunks = {
        **language_markup,
        'STYLE': Path('site/focused.css').read_text(), 'SCRIPT': Path('site/focused.js').read_text(),
        'PLOT': ''.join(chart), 'SUMMARY': ''.join(overview), 'OPTIONS': options,
        'PAYLOAD': json.dumps(data, ensure_ascii=False, separators=(',',':')).replace('</','<\\/'),
        'EXPORT': 'data:text/csv;charset=utf-8;base64,' + base64.b64encode(raw).decode(),
        'REPO': repo, 'SOURCE': repo+'/blob/main/experiments/round-05',
    }
    page = Path('site/focused.html').read_text()
    for name, content in chunks.items():
        page = page.replace(f'@@{name}@@', content)
    assert '@@' not in page
    for key in ('dR_pp', 'dP_pp', 'P15_pct', 'R15_pct', 'loss_pct'):
        assert f"{main['Focused'][key]:.3f}" in page
    Path('docs/index.html').write_text(page)
    Path('docs/LQE_round_5.csv').write_bytes(raw)
    print('Built Focused guide, example and 164 measured results for 17 configurations, plus multilingual tests.')
