"""CPU-only resume tests, with a fake PostgreSQL connection."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_reqo_table3 as collector


class QueryCanceled(Exception):
    pass


class FakeCursor:
    def __init__(self, fail_at=None, timeout_at=None):
        self.fail_at, self.timeout_at = fail_at, timeout_at
        self.timeout = 0
        self.measured = []
        self.settings = []
        self.doc = None

    def __enter__(self): return self
    def __exit__(self, *args): pass

    def execute(self, sql, params=None):
        if 'set_config' in sql:
            name, value = params if params else ('statement_timeout', '0')
            if name != 'statement_timeout':
                assert self.timeout == 0, 'GUC setup ran under measurement timeout'
            self.settings.append((name, value))
            if name == 'statement_timeout': self.timeout = int(value)
        elif sql.startswith('EXPLAIN (ANALYZE'):
            assert self.timeout == 20000
            query = sql.split('SELECT ')[-1]
            self.measured.append(query)
            if query == self.fail_at: raise RuntimeError('simulated disconnect')
            if query == self.timeout_at: raise QueryCanceled()
            self.doc = {'Plan': {'Total Cost': 1, 'Plan Rows': 1}, 'Execution Time': 5}
        elif sql.startswith('EXPLAIN (FORMAT'):
            assert self.timeout == 0
            self.doc = {'Plan': {'Total Cost': 1, 'Plan Rows': 1}}
        else: raise AssertionError(sql)

    def fetchone(self): return ([self.doc],)


class FakeConnection:
    def __init__(self, cursor): self.cur = cursor
    def cursor(self): return self.cur
    def close(self): pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.args = SimpleNamespace(sql_file=root/'input.csv', cache_output=root/'plans_cache.json',
                                    dbname='imdbloadbase', host='/tmp', port=5432, user='hx68',
                                    timeout_ms=20000, dry_run=False)
        self.rows = [dict(query_group_id=0, template_id=1, original_query_id=0,
                          candidate_id=i, sql_text=f'SELECT {i}') for i in range(4)]
        with self.args.sql_file.open('w', newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)

    def tearDown(self): self.temp.cleanup()

    def item(self, i, timed_out=False):
        row=self.rows[i]
        item={k:int(row[k]) for k in collector.ID_FIELDS}
        item.update(sql=row['sql_text'], sql_text=row['sql_text'],
                    guc_settings=collector.candidate_settings(self.args,i), plan={'Total Cost':1,'Plan Rows':1})
        if timed_out: item.update(timed_out=True,timeout_runtime_ms=20000)
        else: item['execution_time_ms']=5
        return item

    def partial(self, items, torn=''):
        p=self.args.cache_output.with_suffix('.partial.json')
        p.write_text('[\n'+',\n'.join(json.dumps(i) for i in items)+torn)
        return p

    def run_collect(self, cur):
        fake=SimpleNamespace(errors=SimpleNamespace(QueryCanceled=QueryCanceled),
                             connect=lambda **kwargs: FakeConnection(cur))
        with patch.dict(sys.modules, {'psycopg2':fake}), contextlib.redirect_stdout(io.StringIO()):
            collector.collect(self.args)

    def test_resume_nonprefix_and_preserve_timeout_then_skip_complete(self):
        saved=[self.item(0),self.item(2,True)]
        old=self.partial(saved);old_bytes=old.read_bytes()
        cur=FakeCursor(timeout_at='3');self.run_collect(cur)
        self.assertEqual(cur.measured,['1','3'])
        items=json.loads(self.args.cache_output.read_text())
        self.assertEqual(len(items),4)
        self.assertEqual([i for i in items if i['candidate_id'] in (0,2)],saved)
        self.assertEqual(list(old.parent.glob('*.resume-backup-*'))[0].read_bytes(),old_bytes)
        self.assertEqual(json.loads(self.args.cache_output.with_suffix('.counts.json').read_text())['timeouts'],2)
        again=FakeCursor();self.run_collect(again);self.assertEqual(again.measured,[])

    def test_second_interruption_is_resumable(self):
        self.partial([self.item(0)])
        with self.assertRaisesRegex(RuntimeError,'disconnect'): self.run_collect(FakeCursor(fail_at='2'))
        cur=FakeCursor();self.run_collect(cur)
        self.assertEqual(cur.measured,['2','3'])
        self.assertEqual(len(json.loads(self.args.cache_output.read_text())),4)

    def test_torn_last_record_is_backed_up_and_recollected(self):
        self.partial([self.item(0)],',\n{"candidate_id":')
        cur=FakeCursor();self.run_collect(cur)
        self.assertEqual(cur.measured,['1','2','3'])
        self.assertEqual(len(json.loads(self.args.cache_output.read_text())),4)

    def test_changed_timeout_or_sql_refuses_to_resume(self):
        p=self.partial([self.item(0)]);before=p.read_bytes()
        self.args.timeout_ms=10000
        with self.assertRaisesRegex(ValueError,'timeout changed'): self.run_collect(FakeCursor())
        self.assertEqual(p.read_bytes(),before)
        self.args.timeout_ms=20000
        obj=self.item(0);obj['sql_text']='SELECT changed';self.partial([obj])
        with self.assertRaisesRegex(ValueError,'SQL changed'): self.run_collect(FakeCursor())

    def test_corrupt_middle_and_duplicate_results_are_rejected(self):
        self.partial([self.item(0)],',\nBROKEN\n'+json.dumps(self.item(1)))
        with self.assertRaisesRegex(ValueError,'corrupt'): self.run_collect(FakeCursor())
        self.partial([self.item(0),self.item(0)])
        with self.assertRaisesRegex(ValueError,'Duplicate cached'): self.run_collect(FakeCursor())

    def test_dry_run_never_writes_or_queries(self):
        p=self.partial([self.item(0),self.item(1,True)]);before=p.read_bytes()
        self.args.dry_run=True;cur=FakeCursor();self.run_collect(cur)
        self.assertEqual(cur.measured,[]);self.assertEqual(p.read_bytes(),before)
        self.assertFalse(self.args.cache_output.exists())
        self.assertEqual(len(list(p.parent.glob('*.resume-backup-*'))),0)


if __name__=='__main__': unittest.main()
