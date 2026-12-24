from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import MagicMock

from vector_search import parse_args, run


class SearchModeTests(unittest.TestCase):
    def test_empty_query_and_orphan_filters_cannot_trigger_rebuild(self):
        cases = [["--ask", ""], ["--ask", "  "], ["--since", "2025-01-01"],
                 ["--until", "2026-01-01"], ["--min-points", "0"],
                 ["--ask", "widgets", "--min-points", "-1"]]
        for args in cases:
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(args)
        self.assertIsNone(parse_args([]).ask)

    def test_search_runs_only_timezone_and_select_with_bound_filters(self):
        db, model = MagicMock(), MagicMock()
        cur = db.cursor.return_value.__enter__.return_value
        args = parse_args(["--ask", "widgets", "--since", "2025-01-01", "--min-points", "50"])
        run(db, model, args)
        zone, query = cur.execute.call_args_list
        self.assertEqual(zone.args[0], "SET TimeZone='UTC'")
        sql, params = query.args
        self.assertTrue(sql.startswith("SELECT "))
        self.assertEqual(params["since"], "2025-01-01")
        self.assertEqual(params["mp"], 50)
        self.assertEqual(params["k"], 8)
