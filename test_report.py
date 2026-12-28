"""Offline checks for the report, notebook and archive layout."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

import experiment
from build_notebook import launch

class TestReport(unittest.TestCase):
    def test_notebook(self):
        nb = json.loads(Path('train.ipynb').read_text(encoding='utf8'))
        self.assertEqual(''.join(nb['cells'][3]['source']),Path('experiment.py').read_text(encoding='utf8'))
        self.assertEqual(''.join(nb['cells'][4]['source']),launch)
        self.assertEqual(nb['metadata']['colab']['gpuType'],'T4')

    def test_plans(self):
        self.assertEqual(len(experiment.PLANS),5)
        n,_ = experiment.PLANS['baseline']
        for name,(steps,weights) in experiment.PLANS.items():
            self.assertEqual(int(n!=steps)+len(weights),int(name!='baseline'))

    def test_archive(self):
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch.object(experiment,'source',return_value=cwd), patch.object(experiment,'evaluate',return_value={}):
            try:
                os.chdir(tmp)
                log = Path('existing')
                log.mkdir()
                for name in ['model_249.pt','events.out.tfevents.test','seconds.txt','private.dat']:
                    (log/name).write_text('10')
                archive = experiment.run('short_250',log)
                with zipfile.ZipFile(archive) as f:
                    self.assertEqual(json.loads(f.read('summary.json'))['wall_seconds'],10)
                    self.assertIn('logs/short_250/model_249.pt',f.namelist())
                    self.assertIn('logs/short_250/events.out.tfevents.test',f.namelist())
                    self.assertFalse(any('private' in p for p in f.namelist()))
            finally:
                os.chdir(cwd)
