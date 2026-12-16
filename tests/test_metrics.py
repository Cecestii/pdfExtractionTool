import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from converter.loading import timed_model
from converter.metrics import compare


class BenchmarkMetrics(unittest.TestCase):
    def test_spacing_delimiters_and_formatting(self):
        ref = r"# Velocità $s = v t$ e $$\frac{x^{2}}{y}$$"
        out = r"**Velocità** \(s=v\,t\) e \[\dfrac{x^2}{y}\]"
        result = compare(ref, out)
        self.assertEqual(result["similarity"], 1)
        self.assertEqual(result["formulas_matched"], 2)
        self.assertEqual(result["formula_similarity"], 1)

    def test_distinct_variables_and_signs(self):
        for candidate in ["$p=VI$", "$P=-VI$", "$P=V+I$", ""]:
            result = compare("Potenza $P=VI$", "Potenza " + candidate)
            self.assertEqual(result["similarity"], 1)
            self.assertEqual(result["formula_similarity"], 0)

    def test_extra_formula_and_no_math(self):
        self.assertAlmostEqual(compare("$x$", "$x$ $y$")["formula_similarity"], 2/3)
        self.assertIsNone(compare("Nota", "Nota")["formula_similarity"])
        self.assertIsNone(compare("x=y", "$x=y$", False)["formula_similarity"])
        self.assertLess(compare("velocità", "velocita")["similarity"], 1)
        self.assertEqual(compare("velocità", "velocita\u0300")["similarity"], 1)

    def test_cold_load_released_on_error(self):
        client = SimpleNamespace(base_url="http://localhost:1235/v1", api_key="test")
        http = MagicMock()
        api = http.Client.return_value.__enter__.return_value
        api.get.return_value.raise_for_status.return_value.json.return_value = {
            "models": [{"key": "vl", "capabilities": {"vision": True}}]}
        api.post.return_value.raise_for_status.return_value.json.return_value = {"instance_id": "vl-1"}
        with patch.dict("sys.modules", {"httpx": http}), patch(
                "converter.loading.perf_counter", side_effect=[10, 14]):
            with self.assertRaises(RuntimeError):
                with timed_model(client, "vl", True) as measurement:
                    self.assertEqual(measurement, ("vl-1", 4))
                    raise RuntimeError("interrupted")
        self.assertEqual(api.post.call_count, 2)
        self.assertTrue(api.post.call_args.args[0].endswith("/unload"))
        self.assertEqual(api.post.call_args.kwargs["json"], {"instance_id": "vl-1"})
