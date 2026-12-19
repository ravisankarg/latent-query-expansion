"""Convert a public QA test file to three disjoint retrieval inputs.

One query per source question and one row per distinct stripped context.
Answers and their positions are ignored. Only the evaluation step reads
which passage corresponds to which question after conversion.
"""
from hashlib import sha256
import pyarrow as pa
import pyarrow.parquet as pq


def convert(raw, name):
    source = pq.read_table(raw/(name+'.source.parquet'), columns=['id', 'question', 'context'])
    seen, corpus, queries, judgments = {}, [], [], []
    for r in source.to_pylist():
        context, question = r['context'].strip(), r['question'].strip()
        assert context and question
        qid = 'q-' + str(r['id'])
        if context not in seen:
            seen[context] = 'd-' + str(len(corpus))
            corpus.append(dict(id=seen[context], text=context))
        queries.append(dict(id=qid, text=question))
        judgments.append({'query-id': qid, 'corpus-id': seen[context], 'score': 1})
    assert len(set(q['id'] for q in queries)) == len(queries)
    assert len(set(q['text'] for q in queries)) == len(queries)
    files = {}
    for role, records in [('corpus', corpus), ('queries', queries), ('qrels', judgments)]:
        target = raw/f'{name}.{role}.parquet'
        pq.write_table(pa.Table.from_pylist(records), target, compression='NONE')
        data = target.read_bytes()
        files[role] = dict(path=target.name, size=len(data), sha256=sha256(data).hexdigest())
    return files
