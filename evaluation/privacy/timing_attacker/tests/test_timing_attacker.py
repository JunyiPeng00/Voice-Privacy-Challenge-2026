import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..evaluate_timing_attacker import evaluate_timing_attacker
from ..model import DurationECAPA
from utils import parse_yaml

CONFIG = """
data_dir: {root}/data
exp_dir: {root}/exp
privacy:
  timing_attacker:
    evaluation:
      results_dir: !ref <exp_dir>/timing_attacker/results
      alignment_dir: !ref <exp_dir>/timing_attacker/alignment
      scenarios: [oo, oa]
      eval_batchsize: 2
      models:
        toy:
          model_dir: !ref <exp_dir>/timing_attacker/models/toy
"""
DURATIONS = "s1-a AA 0.05 B 0.11\ns1-b B 0.20 AA 0.04 K 0.07\ns2-a K 0.10\n"


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        files = {'data/toy_dev_enrolls/utt2spk': "s1-a s1\ns1-b s1\ns2-a s2\n",
                 'data/toy_dev_trials_mixed/utt2spk': "t1 s1\nt2 s2\nt3 s2\n",
                 'data/toy_dev_trials_mixed_anon/utt2spk': "t1 s1\nt2 s2\nt3 s2\n",
                 'data/toy_dev_trials_mixed/trials': "s1 t1 target\ns2 t1 nontarget\ns1 t2 nontarget\ns2 t2 target\n"
                                                     "s2 t3 target\n",
                 'exp/timing_attacker/alignment/toy_dev_enrolls/phone_durations': DURATIONS,
                 # t3 has no alignment: its trial is skipped, as a trial without audio in the ASV evaluation
                 'exp/timing_attacker/alignment/toy_dev_trials_mixed/phone_durations': "t1 AA 0.06 B 0.10\nt2 K 0.12\n",
                 'exp/timing_attacker/alignment/toy_dev_trials_mixed_anon/phone_durations': "t1 AA 0.08 B 0.08\nt2 K 0.08\n",
                 'config.yaml': CONFIG.format(root=self.root)}
        for relative, content in files.items():
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_text(content, encoding='utf-8')
        torch.manual_seed(0)
        model_dir = self.root / 'exp/timing_attacker/models/toy'
        model_dir.mkdir(parents=True)
        save_file(DurationECAPA(phones=3).state_dict(), str(model_dir / 'model.safetensors'))
        (model_dir / 'model.json').write_text(json.dumps({'name': 'toy', 'phones': ['AA', 'B', 'K']}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_scenarios_and_skipped_trials(self):
        params = parse_yaml(self.root / 'config.yaml')
        results = evaluate_timing_attacker(eval_datasets=[('toy_dev_enrolls', 'toy_dev_trials_mixed')],
                                           eval_data_dir=params['data_dir'], params=params['privacy']['timing_attacker'],
                                           device='cpu', anon_data_suffix='_anon')
        self.assertEqual(list(results['trial']), ['original', 'anon'])
        out = self.root / 'exp/timing_attacker/results'
        scores = [(out / name / 'scores').read_text().splitlines()
                  for name in ('toy_dev_enrolls-toy_dev_trials_mixed', 'toy_dev_enrolls-toy_dev_trials_mixed_anon')]
        for lines in scores:
            self.assertEqual([line.split()[:2] for line in lines], [['s1', 't1'], ['s2', 't1'], ['s1', 't2'], ['s2', 't2']])
        self.assertNotEqual(*scores)  # the anonymized trials are scored with their own durations
        self.assertTrue((out / 'results_anon.csv').is_file())

    def test_duration_changes_the_embedding(self):
        model = DurationECAPA(phones=3).eval()
        ids = torch.tensor([[0, 1, 2]])
        a = model(ids, torch.tensor([[5., 11., 7.]]))
        b = model(ids, torch.tensor([[5., 11., 9.]]))
        self.assertEqual(a.shape, (1, 128))
        self.assertFalse(torch.allclose(a, b))
        both = model(ids.repeat(2, 1), torch.tensor([[5., 11., 7.], [5., 11., 9.]]))
        torch.testing.assert_close(both, torch.cat((a, b)), atol=1e-5, rtol=0)


if __name__ == '__main__':
    unittest.main()
