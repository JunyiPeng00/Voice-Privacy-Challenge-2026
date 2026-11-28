"""Evaluation of the timing attacker.

The attack scenarios are those of the ASV evaluation: ``oo`` (original enrollment and trial data), ``oa`` (original
enrollment, anonymized trial data) and ``aa`` (both anonymized).
"""
import pandas as pd

from ..asv.asv import ASV
from .extraction import TimingExtraction
from .model import load_model


class TimingASV(ASV):
    """Trial scoring and EER of the ASV evaluation (cosine), on the embeddings of a TimingExtraction."""

    def __init__(self, extractor, score_save_dir):
        # ASV.__init__ builds an audio SpeakerExtraction; only the cosine scoring is reused
        self.extractor = extractor
        self.score_save_dir = score_save_dir
        self.distance = 'cosine'


def load_attacker(params, dataset_name, device, force_compute=False):
    """TimingASV for a dataset; its model is chosen by the dataset prefix (libri, en, de, ...)."""
    eval_params = params['evaluation']
    model, meta = load_model(eval_params['models'][dataset_name.split('_')[0]]['model_dir'], device=device)
    score_save_dir = eval_params['results_dir'] / 'cosine_out'
    extractor = TimingExtraction(model=model, phones=meta['phones'], alignment_dir=eval_params['alignment_dir'],
                                 results_dir=score_save_dir / 'emb_timing', batch_size=eval_params['eval_batchsize'],
                                 force_compute=force_compute)
    score_save_dir.mkdir(parents=True, exist_ok=True)
    return TimingASV(extractor=extractor, score_save_dir=score_save_dir)


def evaluate_timing_attacker(eval_datasets, eval_data_dir, params, device, anon_data_suffix, force_compute=False):
    save_dir = params['evaluation']['results_dir']
    get_suffix = lambda x: f'{anon_data_suffix}' if x == 'a' else ''
    results = []

    for enroll, trial in eval_datasets:
        asv = load_attacker(params, trial, device, force_compute=force_compute)
        for scenario in params['evaluation']['scenarios']:
            enroll_name = f'{enroll}{get_suffix(scenario[0])}'
            test_name = f'{trial}{get_suffix(scenario[1])}'

            EER = asv.eer_compute(enrol_dir=eval_data_dir / enroll_name, test_dir=eval_data_dir / test_name,
                                  trial_runs_file=eval_data_dir / trial / 'trials')
            EER = round(EER * 100, 3)

            print(f'{enroll_name}-{test_name}: {scenario.upper()}-EER={EER}')
            trials_info = trial.split('_')
            gender = trials_info[3]
            if 'common' in trial:
                gender += '_common'

            results.append({'dataset': trials_info[0], 'split': trials_info[1], 'gender': gender,
                            'enrollment': 'original' if scenario[0] == 'o' else 'anon',
                            'trial': 'original' if scenario[1] == 'o' else 'anon', 'EER': EER})

    results_df = pd.DataFrame(results)
    print(results_df)
    results_df.to_csv(save_dir / f'results{anon_data_suffix}.csv')
    return results_df
