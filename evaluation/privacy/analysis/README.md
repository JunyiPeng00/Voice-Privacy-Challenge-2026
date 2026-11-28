# Analysis of the attackers

Tools and figures to look at the results of three attackers side by side:

| Attacker | Uses | Evaluation | Documentation |
|---|---|---|---|
| ASV | the voice | `run_evaluation.py` | main [README](../../../README.md) |
| Text | the transcript | `run_text_attacker.py` | [text_attacker](../text_attacker/README.md) |
| Timing | the phone durations | `run_timing_attacker.py` | [timing_attacker](../timing_attacker/README.md) |

All three write a `scores` file per enrollment and trial set (`<enrollment speaker> <trial utterance> <score>`) and
an EER on the same trial lists, so their results can be compared trial by trial. Three analyses are provided:

| Analysis | Question | Tool |
|---|---|---|
| [EER overview](#eer-overview) | How does each anonymization system fare against each attacker? | `plot_eer.py` |
| [Association of two attackers](#association-of-two-attackers) | Do two attackers confuse the same trials? | `association.py`, `plot_pairs.py`, `plot_association.py` |
| [Word importance](#word-importance) | Which words does a decision of the text attacker depend on? | `word_importance.py` |

The figures below are for Track 1 (`libri_test`): original data, the four challenge baselines B2 to B5, kNN-VC and an
ASR+TTS cascade (Whisper transcripts read by a TTS system). Their values are in [tables/](tables/); the ASV attacker is
the semi-informed one of the challenge, the text attacker reads the transcripts of the ASR evaluation model
(`asr_anon`), the timing attacker has original enrollment and anonymized trial data (`oa`). All values are point
estimates.

## EER overview

`plot_eer.py` draws the EER of every attacker for every system; the gray band marks chance (50 %) ± 5 points. It
reads a tab-separated file with the columns `system, attacker, EER`, filled from the `results*.csv` files of the
three evaluations.

```bash
python -m evaluation.privacy.analysis.plot_eer --values evaluation/privacy/analysis/tables/eer_track1_test.tsv \
    --out eer.png --label 'Anonymization system (Track 1, libri_test)'
```

![EER of the three attackers, Track 1 libri_test](figures/eer_track1_test.png)

The ASV EER rises from 2 % on original data to 23–30 % for B3, B4, B5 and the ASR+TTS cascade. The text attacker
stays at 35–36 % for every system: none of them changes what is said. The timing attacker stays between 29 % and 32 %
for B2 to B5 and at 23 % for kNN-VC, close to the 21 % on original data; only the ASR+TTS cascade, which generates
new durations, moves it to chance. For B5 and the ASR+TTS cascade the ASV attacker is no longer much stronger than
the text attacker.

## Association of two attackers

`association.py` computes rho_dc: the Spearman correlation between the scores of two attackers on the nontarget
trials, after the mean of each enrollment speaker and of each trial utterance has been removed from both. A value
near zero means that the two attackers confuse different trials, so that combining them helps; a high value means
that they rely on the same information.

```bash
python -m evaluation.privacy.analysis.association --trials data/libri_test_trials_mixed/trials \
    --scores exp/asv_ssl/libri_test_enrolls-libri_test_trials_mixed/scores \
             exp/text_attacker/results/track1/libri_test_enrolls-libri_test_trials_mixed/scores
```

rho_dc of the three pairs on original data, test sets ([tables/association_original_test.tsv](tables/association_original_test.tsv)):

| Dataset | ASV, text | ASV, timing | Text, timing |
|---|---|---|---|
| `libri_test` | 0.14 | 0.36 | 0.16 |
| `en_test` | 0.07 | 0.22 | 0.13 |
| `de_test` | 0.02 | 0.47 | 0.07 |
| `es_test` | 0.01 | 0.40 | 0.06 |
| `fr_test` | -0.03 | 0.50 | 0.00 |

The ASV attacker and the timing attacker agree on which nontarget trials are hard; the text attacker is nearly
unrelated to both in Track 2.

`plot_pairs.py` draws this table, one group per dataset and one marker per pair of attackers:

```bash
python -m evaluation.privacy.analysis.plot_pairs \
    --values evaluation/privacy/analysis/tables/association_original_test.tsv --out pairs.png \
    --label 'Dataset (original data)'
```

![Association of every pair of attackers on original data](figures/association_pairs_original_test.png)

`plot_association.py` draws rho_dc for several systems, with the pretrained and the fine-tuned (semi-informed) ASV
model of each system connected by a line. It reads a tab-separated file with the columns
`system, language, pretrained, fine_tuned`; the row of the system `original` gives the dashed line.

```bash
python -m evaluation.privacy.analysis.plot_association \
    --values evaluation/privacy/analysis/tables/association_asv_text_track1_test.tsv --out rho_dc.png \
    --label 'ASV-text association ($\rho_{\mathrm{dc}}$), libri_test; dashed: original speech'
```

![ASV-text association, Track 1 libri_test](figures/association_asv_text_track1_test.png)

For B3, B5 and the ASR+TTS cascade the fine-tuned ASV model is more associated with the text attacker than the
pretrained one (0.34, 0.41, 0.30 against 0.22, 0.24, 0.19): when little of the voice is left, fine-tuning on
anonymized speech moves the ASV model towards the content.

## Word importance

`word_importance.py` shows which words of a trial transcript change the score of the text attacker when deleted. For
every word, the word is deleted from the trial transcript, the transcript is encoded again, and the drop of the trial
score is the importance of the word (occlusion). The dataset is scored as in the evaluation; the selected trials are
written to `exp/analysis/word_importance/<enrolls>-<trial text directory>_<speaker>_<label>.html` (the transcript of
each trial with its words tinted by importance, the label and the decision at the EER threshold of the dataset) and
`.tsv` (one line per word).

```bash
python -m evaluation.privacy.analysis.word_importance --config configs/track1/eval_text.yaml \
    --dataset libri_dev --speaker 1673 --label target --num 5
```

Options: `--speaker` (enrollment speaker, all if not given), `--label target|nontarget|all`,
`--order list|score|random`, `--num`, `--trial_text ref|asr_orig|asr_anon`, `--enrolls` and `--trials` (the split,
if the dataset has several), `--overwrite` (as for `run_text_attacker.py`).

Green: the word pushes the trial towards "same speaker", red: towards "different speaker"; the tint is relative to
the strongest word of the trial.

![Word importance of six target trials of libri_dev](../text_attacker/figures/word_importance.svg)

The examples and their reading are in the [text attacker README](../text_attacker/README.md#which-words-drive-a-decision).
