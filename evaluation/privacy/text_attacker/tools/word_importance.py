"""Which words of a trial transcript drive the decision of the text attacker?

Word importance by occlusion: a word's importance for a trial is the drop of the trial score when the word is deleted
from the trial transcript and the transcript is encoded again,

    importance(word) = score(transcript) - score(transcript without the word).

A positive value means the word pushes the trial towards "same speaker", a negative value towards "different
speaker". The values are measured, not approximated from gradients, and they refer to the trial side only: the
embedding of the enrollment speaker is kept fixed. The dataset is scored as in the evaluation, then the selected
trials are explained. Writes an HTML page (words tinted by importance) and a table of the word values.

Example:
    python -m evaluation.privacy.text_attacker.tools.word_importance --config configs/track1/eval_text.yaml --dataset libri_dev \
        --speaker 1673 --label target --num 5
"""
import html
import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_distances
from speechbrain.utils.metric_stats import EER

from ..evaluate_text_attacker import load_attacker, load_encoder, trial_text_dir
from utils import parse_yaml, write_table
from utils.data_io import read_table


@torch.inference_mode()
def word_occlusion(encoder, head, enrol_vector, text, max_length=96):
    """Importance of every word of ``text`` for its score against ``enrol_vector``.

    Args:
        enrol_vector: embedding of the enrollment speaker
        text: trial transcript; words are separated by whitespace

    Returns:
        words: list of the words
        importance: float array, one value per word (see the module docstring)
    """
    words = text.split()
    variants = [text] + [' '.join(words[:i] + words[i + 1:]) for i in range(len(words))]
    pooled = torch.from_numpy(encoder.pool(variants, max_length=max_length)).to(encoder.device)
    scores = 1 - cosine_distances(X=enrol_vector[None], Y=head.embed(pooled).cpu())[0]
    return words, scores[0] - scores[1:]


def _tint(value, scale):
    if value == 0:
        return 'transparent'
    strength = min(1.0, abs(value) / scale) ** 0.8 * 0.85
    color = '38, 160, 65' if value > 0 else '218, 55, 50'      # green: same speaker, red: different speaker
    return f'rgba({color}, {strength:.3f})'


def render_html(rows, title='Text attacker: word importance'):
    """A self-contained HTML page with one table row per explained trial.

    Args:
        rows: list of dicts with keys enrol, utt, label, score, threshold, words, importance
    """
    body = []
    for row in rows:
        scale = np.abs(row["importance"]).max(initial=0.0)
        words = " ".join(
            f'<span style="background:{_tint(value, scale)}" title="{value:+.4f}">{html.escape(word)}</span>'
            for word, value in zip(row["words"], row["importance"]))
        accepted = row["score"] > row["threshold"]
        body.append(
            f'<tr><td>{html.escape(str(row["enrol"]))}</td><td>{html.escape(str(row["utt"]))}</td>'
            f'<td>{row["label"]}</td>'
            f'<td class="{"acc" if accepted else "rej"}">{"accept" if accepted else "reject"} ({row["score"]:.2f})</td>'
            f'<td class="num">{float(np.sum(row["importance"])):+.2f}</td><td class="text">{words}</td></tr>')
    threshold = f'{rows[0]["threshold"]:.3f}'
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1c2330; background: #ffffff; }}
h1 {{ font-size: 1.2rem; }}
p {{ max-width: 80ch; color: #4a5361; font-size: 14px; }}
table {{ border-collapse: collapse; font-size: 14px; }}
th, td {{ text-align: left; vertical-align: top; padding: 6px 10px; border-bottom: 1px solid #dde1e7; white-space: nowrap; }}
th {{ color: #4a5361; font-weight: 500; }}
td.text {{ white-space: normal; font-family: Georgia, serif; font-size: 16px; line-height: 1.9; min-width: 28ch; }}
td.text span {{ padding: 1px 2px; border-radius: 3px; }}
td.num {{ font-variant-numeric: tabular-nums; }}
td.acc {{ color: #1a6b2c; }} td.rej {{ color: #9b1c1c; }}
.key span {{ padding: 1px 6px; border-radius: 3px; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Each word is tinted by the drop of the trial score when the word is deleted from the trial transcript:
<span class="key"><span style="background:rgba(38, 160, 65, 0.6)">pushes towards &ldquo;same speaker&rdquo;</span>
<span style="background:rgba(218, 55, 50, 0.6)">pushes towards &ldquo;different speaker&rdquo;</span></span>.
The tint is relative to the strongest word of the row; hover over a word for its value. A trial is accepted when
its score is above the EER threshold of the dataset ({threshold}). &ldquo;Sum&rdquo; is the sum of the word values.</p>
<table>
<tr><th>Enrollment speaker</th><th>Trial utterance</th><th>Label</th><th>Decision (score)</th><th>Sum</th><th>Word importance</th></tr>
{chr(10).join(body)}
</table>
</body></html>
"""


def explain_trials(params, dataset_name, asv, speaker=None, label='all', num=5, order='list', trial_source='ref',
                   enrolls=None, trials=None):
    """Explain trials of one dataset.

    Args:
        params: config parsed by ``utils.parse_yaml`` (the config of run_text_attacker.py)
        dataset_name: one of ``privacy.text_attacker.dataset_name``
        asv: TextASV of the dataset (``load_attacker``)
        speaker: enrollment speaker to restrict the trials to, or None
        label: 'target', 'nontarget' or 'all'
        num: number of trials to explain
        order: 'list' (order of the trial list), 'score' (highest scores first) or 'random'
        trial_source: 'ref', 'asr_orig' or 'asr_anon'
        enrolls, trials: enrollment and trial split of the dataset; the first one if not given

    Returns:
        DataFrame with one row per trial and the columns enrol_set, trial_set, enrol, utt, label, score, threshold,
        words, importance; the decision is score > threshold
    """
    dataset = [d for d in params['datasets'] if d['name'] == dataset_name][0]
    eval_data_dir = params['data_dir']
    enrol_dir = eval_data_dir / f'{dataset["data"]}{enrolls or dataset["enrolls"][0]}'
    trial = f'{dataset["data"]}{trials or dataset["trials"][0]}'
    test_dir = trial_text_dir(trial_source, eval_data_dir, trial,
                              params['privacy']['text_attacker']['evaluation']['asr_text_dir'], params['anon_data_suffix'])
    trials_file = eval_data_dir / trial / 'trials'

    # score the whole dataset to get the EER threshold the decisions refer to
    asv.eer_compute(enrol_dir=enrol_dir, test_dir=test_dir, trial_runs_file=trials_file)
    scores = read_table(asv.score_save_dir.parent / f'{enrol_dir.name}-{test_dir.name}' / 'scores',
                        names=['enrol', 'utt', 'score'], dtype=[str, str, float])
    labels = read_table(trials_file, names=['enrol', 'utt', 'label'], dtype=str)
    rows = scores.merge(labels.drop_duplicates(['enrol', 'utt'], keep='last'))
    target = rows['label'] == 'target'
    _, threshold = EER(torch.tensor(rows['score'][target].values), torch.tensor(rows['score'][~target].values))

    if speaker is not None:
        rows = rows[rows['enrol'] == speaker]
    if label != 'all':
        rows = rows[rows['label'] == label]
    if order == 'score':
        rows = rows.sort_values('score', ascending=False)
    elif order == 'random':
        rows = rows.sample(frac=1, random_state=0)
    rows = rows.head(num).assign(enrol_set=enrol_dir.name, trial_set=test_dir.name, threshold=threshold)

    extractor = asv.extractor
    enrol_vectors = extractor.extract_speakers(enrol_dir, emb_level='spk')
    text = extractor.read_text(test_dir)
    explained = [word_occlusion(extractor.encoder, extractor.head,
                                 enrol_vectors.get_embedding_for_identifier(enrol), text[utt], extractor.max_length)
                 for enrol, utt in zip(rows['enrol'], rows['utt'])]
    return rows.assign(words=[words for words, _ in explained], importance=[values for _, values in explained])


def word_table(rows):
    """One row per word: enrol, utt, label, score, threshold, position, word, importance."""
    table = rows.assign(position=[list(range(len(words))) for words in rows['words']])
    table = table.explode(['position', 'words', 'importance']).rename(columns={'words': 'word'}).dropna(subset=['position'])
    return table[['enrol', 'utt', 'label', 'score', 'threshold', 'position', 'word', 'importance']]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='configs/track1/eval_text.yaml')
    parser.add_argument('--overwrite', type=str, default='{}')
    parser.add_argument('--dataset', required=True, help='e.g. libri_dev, en_test')
    parser.add_argument('--speaker', default=None, help='enrollment speaker; all speakers if not given')
    parser.add_argument('--label', default='all', choices=['target', 'nontarget', 'all'])
    parser.add_argument('--num', type=int, default=5, help='number of trials to explain')
    parser.add_argument('--order', default='list', choices=['list', 'score', 'random'])
    parser.add_argument('--trial_text', default='ref', choices=['ref', 'asr_orig', 'asr_anon'])
    parser.add_argument('--enrolls', default=None, help='enrollment split; the first one of the dataset if not given')
    parser.add_argument('--trials', default=None, help='trial split; the first one of the dataset if not given')
    args = parser.parse_args()

    params = parse_yaml(Path(args.config), overrides=json.loads(args.overwrite))
    attacker_params = params['privacy']['text_attacker']
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    asv = load_attacker(attacker_params, args.dataset, load_encoder(attacker_params, device))
    rows = explain_trials(params, args.dataset, asv, speaker=args.speaker, label=args.label, num=args.num,
                          order=args.order, trial_source=args.trial_text, enrolls=args.enrolls, trials=args.trials)

    out_dir = params['exp_dir'] / 'text_attacker' / 'word_importance'
    out_dir.mkdir(parents=True, exist_ok=True)
    # named after the enrollment and trial sets that were used, as the result directories of the evaluation
    sets = f'{rows["enrol_set"].iloc[0]}-{rows["trial_set"].iloc[0]}'
    name = f'{sets}_{args.speaker or "all"}_{args.label}'
    title = f'Text attacker: {sets}, enrollment speaker {args.speaker or "all"}, {args.label} trials'
    (out_dir / f'{name}.html').write_text(render_html(rows.to_dict('records'), title=title), encoding='utf-8')
    write_table(out_dir / f'{name}.tsv', word_table(rows), sep='\t', save_header=True)
    for row in rows.itertuples():
        top = sorted(zip(row.words, row.importance), key=lambda pair: -pair[1])[:3]
        print(f'{row.enrol} {row.utt} {row.label} score={row.score:.3f} top words: '
              + ', '.join(f'{word} ({value:+.3f})' for word, value in top))
    print(f'Wrote {out_dir / name}.html and .tsv')
