"""CPU-only timing-contract tests: python -m unittest discover -s tests -v.

The CSV/label helpers are compiled from their real source functions so these
tests do not require importing the unrelated GPU model/training stack.
They do not exercise PyTorch serialization or model training.
"""
import ast
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Utils"))
from plan_runtime import (
    RuntimeMetricError, cache_timing_fields, execution_runtime_label,
    plan_timing_metadata, require_execution_time_dataset,
)
from summarize_fold_runtimes import load_selection_rows


def source_functions(path, names):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    scope = {"np": np, "csv": csv, "Path": Path, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


class ExecutionTimeTests(unittest.TestCase):
    def item(self, root=10, execution=30):
        return {"plan": {"Actual Total Time": root,
                         "Plans": [{"Actual Total Time": 4}]},
                "execution_time_ms": execution, "planning_time_ms": 2}

    def test_collection_keeps_statement_timing_without_mutating_operators(self):
        item = self.item()
        doc = {"Plan": item["plan"], "Execution Time": 30, "Planning Time": 2}
        before = json.dumps(doc)
        fields = cache_timing_fields(doc, analyze=True)
        metadata = plan_timing_metadata({"plan": doc["Plan"], **fields})
        self.assertEqual(execution_runtime_label(metadata), 30)
        self.assertEqual(metadata["root_actual_total_time_ms"], 10)
        self.assertEqual(json.dumps(doc), before)

    def test_old_cache_cannot_supply_execution_time(self):
        with self.assertRaisesRegex(RuntimeMetricError, "top-level Execution Time"):
            cache_timing_fields({"Plan": {"Actual Total Time": 10}}, True)
        with self.assertRaisesRegex(RuntimeMetricError, "Recollect"):
            plan_timing_metadata({"plan": {"Actual Total Time": 10}})

    def test_inference_without_analyze_has_no_training_label(self):
        metadata = plan_timing_metadata({"plan": {}}, require_label=False)
        self.assertNotIn("runtime_label_ms", metadata)
        self.assertEqual(cache_timing_fields({"Plan": {}}, False), {})

    def test_timeout_is_explicit_penalty_not_measured_time(self):
        item = {"plan": {}, "timed_out": True, "timeout_runtime_ms": 60000}
        metadata = plan_timing_metadata(item)
        self.assertTrue(metadata["runtime_is_censored"])
        self.assertEqual(execution_runtime_label(metadata), 60000)
        self.assertNotIn("execution_time_ms", metadata)
        self.assertNotIn("root_actual_total_time_ms", metadata)
        with self.assertRaises(RuntimeMetricError):
            plan_timing_metadata({**item, "execution_time_ms": 12})

    def test_invalid_or_mislabeled_times_fail(self):
        for value in (-1, float("nan"), float("inf"), "bad"):
            with self.subTest(value=value), self.assertRaises(RuntimeMetricError):
                plan_timing_metadata(self.item(execution=value))
        metadata = plan_timing_metadata(self.item())
        for overrides in ({"runtime_metric": "actual_total_time"},
                          {"runtime_unit": "s"}, {"runtime_label_ms": 10}):
            with self.subTest(overrides=overrides), self.assertRaises(RuntimeMetricError):
                execution_runtime_label({**metadata, **overrides})

    def test_converter_rejects_legacy_and_inconsistent_labels(self):
        functions = source_functions(ROOT / "Utils/reqo_pt_to_npy.py",
                                     ["get_data_attr", "get_runtime_ms"])
        read = functions["get_runtime_ms"]
        metadata = plan_timing_metadata(self.item())
        self.assertEqual(read(SimpleNamespace(), metadata), 30)
        with self.assertRaises(RuntimeMetricError):
            read(SimpleNamespace(), {"root_actual_total_time_ms": 10})

        class ScalarTensor:
            def __init__(self, value): self.value = value

            def detach(self): return self

            def cpu(self): return self

            def view(self, *_): return self

            def __getitem__(self, _): return self

            def item(self): return self.value

        self.assertEqual(read(SimpleNamespace(y=ScalarTensor(30)), metadata), 30)
        with self.assertRaisesRegex(RuntimeMetricError, "data.y disagrees"):
            read(SimpleNamespace(y=ScalarTensor(10)), metadata)

    def test_training_requires_new_dataset_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(RuntimeMetricError, "Missing runtime manifest"):
                require_execution_time_dataset(directory, "db")
            path = directory / "postgresql_db_executed_query_conversion_summary.json"
            path.write_text('{"runtime_metric": "actual_total_time", "runtime_unit": "ms"}')
            with self.assertRaises(RuntimeMetricError):
                require_execution_time_dataset(directory, "db")
            path.write_text('{"runtime_metric": "execution_time", "runtime_unit": "ms"}')
            require_execution_time_dataset(directory, "db")

    def test_execution_labels_drive_selection_exports_and_summary(self):
        names = ["_safe_ratio", "_get_candidate_id", "_blank_if_none",
                 "_default_query_metadata", "_normalize_query_metadata",
                 "_metadata_for_index", "_two_fold_context",
                 "write_query_selection_details", "write_candidate_score_details"]
        functions = source_functions(ROOT / "train.py", names)
        # Root times prefer A, but statement times prefer B. Optimal must flip.
        labels = [execution_runtime_label(plan_timing_metadata(self.item(root, execution)))
                  for root, execution in [(10, 30), (20, 25)]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in (1, 2):
                directory = root / f"fold_{fold}"
                directory.mkdir()
                kwargs = dict(fold_id=fold, query_index_i=[0],
                              query_metadata_i=[{"template_id": 1, "original_query_id": fold}],
                              query_plans_index_i=[["A", "B"]], query_plans_index_num_i=[2],
                              query_postgres_cost_i=[[2, 1]], pred_iv=[0, 1],
                              actual_latency=labels, runtime_metric="execution_time")
                functions["write_query_selection_details"](
                    filename=directory / f"reqo_fold_{fold}_query_selection.csv", **kwargs)
                path = directory / "candidates.csv"
                functions["write_candidate_score_details"](filename=path, **kwargs)
                with path.open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([float(r["actual_runtime_ms"]) for r in rows], labels)
                self.assertEqual(rows[1]["is_optimal_choice"], "True")
            rows = load_selection_rows(root)
            self.assertEqual(len(rows), 2)
            for row in rows.values():
                self.assertEqual(row["reqo_runtime_ms"], 30)
                self.assertEqual(row["min_cost_runtime_ms"], 25)
                self.assertEqual(row["oracle_runtime_ms"], 25)
            path = root / "fold_2/reqo_fold_2_query_selection.csv"
            original = path.read_text()
            path.write_text(original.replace("execution_time", "actual_total_time"))
            with self.assertRaisesRegex(ValueError, "requires execution_time"):
                load_selection_rows(root)
            path.write_text(original.replace("runtime_metric", "legacy_metric"))
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_selection_rows(root)


if __name__ == "__main__":
    unittest.main()
