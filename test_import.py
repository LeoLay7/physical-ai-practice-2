import json
from pathlib import Path
import tempfile
import unittest

from import_results import validate, parse_notebook


class ImportTests(unittest.TestCase):
    def test_validation(self):
        # Fixture only. No experiment files are created.
        info = json.loads(Path("results/baseline/summary.json").read_text())
        info.update(name="box_target_strong", weights={"box_target":40.0})
        csv_text = Path("results/baseline/episodes.csv").read_text()
        data = [(1000,info["mean_reward"])]
        with tempfile.TemporaryDirectory() as tmp:
            nb = Path(tmp)/"test.ipynb"
            text = json.dumps(info)+" "+csv_text+"\nbox_target_strong curve "+repr(data)
            nb.write_text(json.dumps({"cells":[{"outputs":[{"text":[text]}]}]}))
            args, = parse_notebook(nb)
            self.assertEqual(len(validate(*args)),10)
        with self.assertRaises(ValueError):
            validate(info,csv_text.replace("\n42,", "\n99,"),data)
        with self.assertRaises(ValueError):
            validate(info,csv_text,[(1000,0)])
        with self.assertRaises(ValueError):
            validate(dict(info, weights={}),csv_text,data)
