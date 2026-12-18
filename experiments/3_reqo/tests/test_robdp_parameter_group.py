"""Exercise real runner entrypoints without connecting to PostgreSQL."""
import argparse
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_imdb_with_robdp as direct
import run_imdb_with_robdp_hints as hints


class ParameterGroupTests(unittest.TestCase):
    def arguments(self, group):
        return ['runner', '--dbname', 'db', '--user', 'user',
                '--sqls-dir', '/unused', '--workload-name', 'cardinality',
                '--results-path', '/unused', '--parameter-group', group]

    def test_both_runners_execute_exactly_the_requested_group(self):
        for module in (direct, hints):
            for group, add, objective, retain, strategy in (
                    ('1x1__0x0', 1, 1, 0, 0),
                    ('8x1__0x0', 8, 1, 0, 0),
                    ('1x3/8x1', 1, 3, 8, 1),
            ):
                with self.subTest(runner=module.__name__, group=group):
                    argv = self.arguments(group)
                    if module is hints:
                        argv += ['--final-level-path-limit', '13']
                    with patch.object(sys, 'argv', argv), \
                            patch.object(module, 'load_sql_groups_from_args', return_value={1: {0: 'SELECT 1'}}), \
                            patch.object(module, 'print_sql_group_statistics'), \
                            patch.object(module, 'run_workload') as run:
                        module.main()
                    run.assert_called_once()
                    groups = run.call_args.kwargs['additional_guc_dict_list']
                    expected = dict(add_path_limit=add, main_objective_id=objective,
                                    retain_path_limit=retain, retain_strategy_id=strategy,
                                    final_score_id=objective)
                    if module is hints:
                        expected['final_level_path_limit'] = 13
                        self.assertIs(run.call_args.kwargs['pre_profile_guc_builder'], hints.build_hint_path_guc_dict)
                    self.assertEqual(groups, [expected])
                    self.assertEqual(str(direct.build_parameter_group_path(groups[0])), group.replace('__', '/'))

    def test_invalid_group_is_rejected_before_execution(self):
        for value in ('8', '8x1__0', '0x1__0x0', '8x17__0x0', '8x1__0x17', '-1x1__0x0'):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                direct.parse_parameter_group(value)

    def test_missing_or_multiple_groups_are_rejected(self):
        for argv in (self.arguments('8x1__0x0')[:-2], self.arguments('8x1__0x0') + ['1x1__0x0']):
            with self.subTest(argv=argv), patch.object(sys, 'argv', argv), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                direct.parse_args()
            self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
