import json
from pathlib import Path
import tempfile
import unittest

from import_results import validate, parse_notebook


class ImportTests(unittest.TestCase):
    def test_repeat_isolated(self):
        import shutil
        import zipfile
        import subprocess
        import sys
        sample=Path("results/short_250").resolve()
        script=Path("import_results.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dest=root/"results/short_250"
            shutil.copytree(sample,dest)
            shutil.copy("README.md",root/"README.md")
            summary=(dest/"summary.json").read_bytes()
            info=json.loads(summary)
            info["wall_seconds"]+=1
            with zipfile.ZipFile(root/"test.zip","w") as z:
                z.writestr("summary.json",json.dumps(info))
                z.write(dest/"episodes.csv","episodes.csv")
                z.writestr("reward.csv","step,mean_reward\n"+"".join(f"{s},{info['mean_reward']}\n" for s in range(250)))
            for _ in range(2):
                subprocess.run([sys.executable,str(script),"test.zip"],check=True,cwd=root)
            self.assertEqual((dest/"summary.json").read_bytes(),summary)
            self.assertEqual(json.loads((root/"results/repeats/short_250/summary.json").read_text()),info)
            self.assertEqual((root/"README.md").read_text(encoding="utf8").count("## Контрольные повторы"),1)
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
