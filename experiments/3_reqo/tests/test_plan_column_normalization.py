"""Test the actual column-normalization functions without GPU dependencies."""
import ast
import copy
from datetime import datetime
from pathlib import Path
import re
import unittest


SOURCE = Path(__file__).resolve().parents[1] / 'Utils/query_plan_feature_extraction.py'
tree = ast.parse(SOURCE.read_text())
names = {'replace_aliases_and_columns', 'extract_predicates', 'clean_value', 'Text_extraction'}
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
scope = {'copy': copy, 're': re, 'datetime': datetime}
exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), 'exec'), scope)
normalize = scope['replace_aliases_and_columns']


class PlanColumnNormalizationTests(unittest.TestCase):
    def scan(self, text):
        return {'Node Type': 'Seq Scan', 'Relation Name': 'customer_demographics',
                'Alias': 'cd', 'Filter': text}

    def test_bare_column_and_numeric_predicate_reach_feature_encoder(self):
        result = normalize(self.scan('(cd_dep_count = 3)'), ['cd_dep_count'])
        text = result['Filter']
        self.assertEqual(text, '(customer_demographics.cd_dep_count = 3)')
        column = 'customer_demographics.cd_dep_count'
        features = scope['Text_extraction'](
            text, {'customer_demographics': 0}, {}, {column: 0}, {column: [0, 10, .1]})
        self.assertAlmostEqual(features[2], 1.3)  # table feature, then column equality slot.

    def test_alias_is_replaced_and_text_predicate_is_recognized(self):
        result = normalize(self.scan("(cd.cd_marital_status = 'M'::bpchar)"), ['cd_marital_status'])
        self.assertEqual(scope['extract_predicates'](result['Filter']),
                         [['customer_demographics.cd_marital_status', '=', 'M']])

    def test_join_aliases_on_both_sides(self):
        plan = {'Node Type': 'Hash Join', 'Hash Cond': '(ss.ss_customer_sk = c.c_customer_sk)',
                'Plans': [{'Relation Name': 'store_sales', 'Alias': 'ss'},
                          {'Relation Name': 'customer', 'Alias': 'c'}]}
        result = normalize(plan, ['ss_customer_sk', 'c_customer_sk'])
        self.assertEqual(result['Hash Cond'], '(store_sales.ss_customer_sk = customer.c_customer_sk)')

    def test_qualified_columns_are_not_prefixed_twice(self):
        text = '(customer_demographics.cd_dep_count = 3 AND cd_dep_count = 2)'
        result = normalize(self.scan(text), ['cd_dep_count'])
        self.assertEqual(result['Filter'],
                         '(customer_demographics.cd_dep_count = 3 AND customer_demographics.cd_dep_count = 2)')

    def test_word_boundaries_and_original_plan_are_preserved(self):
        plan = self.scan('(other_cd_dep_count = 4 AND cd_dep_count = 2)')
        before = copy.deepcopy(plan)
        result = normalize(plan, ['cd_dep_count'])
        self.assertIn('other_cd_dep_count = 4', result['Filter'])
        self.assertEqual(plan, before)

    def test_parent_without_relation_does_not_guess_a_bare_columns_table(self):
        plan = {'Node Type': 'Aggregate', 'Output': ['sum(cd_dep_count)'],
                'Plans': [self.scan('(cd_dep_count = 3)')]}
        result = normalize(plan, ['cd_dep_count'])
        self.assertEqual(result['Output'], ['sum(cd_dep_count)'])
        self.assertEqual(result['Plans'][0]['Filter'], '(customer_demographics.cd_dep_count = 3)')


if __name__ == '__main__':
    unittest.main()
