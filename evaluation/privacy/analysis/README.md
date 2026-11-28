# Analysis of the attackers

Tools and figures to look at the results of three attackers side by side:

| Attacker | Uses | Evaluation | Documentation |
|---|---|---|---|
| ASV | the voice | `run_evaluation.py` | main [README](../../../README.md) |
| Text | the transcript | `run_text_attacker.py` | [text_attacker](../text_attacker/README.md) |
| Timing | the phone durations | `run_timing_attacker.py` | [timing_attacker](../timing_attacker/README.md) |

All three write a `scores` file per enrollment and trial set (`<enrollment speaker> <trial utterance> <score>`) for
the same trial lists, so their results can be compared trial by trial. The analysis reads these files only:

| Analysis | Question | Tool |
|---|---|---|
| [EER overview](#eer-overview) | Does each attack work, and does each anonymization system hold against it? | `eer_statistics.py` |
| [Relation of the attackers](#relation-of-the-attackers) | Do the attackers link the same trials, and what does each add? | `overlap.py`, `association.py` |

Each tool takes a list of runs, a tab-separated file with the columns `system, attacker, trials, scores` (one line
per attacker and system with its trial list and its `scores` file), and writes a table; `visualization.py` draws
the tables. `scores.py` reads the score files and computes the EER for all of them.

The figures below are for Track 1 (`libri_test`): original data, the four challenge baselines B2 to B5, kNN-VC and an
ASR+TTS cascade (Whisper transcripts read by a TTS system). Their tables are in [tables/](tables/); the ASV attacker
is the semi-informed one of the challenge, the text attacker reads the transcripts of the ASR evaluation model
(`asr_anon`), the timing attacker has original enrollment and anonymized trial data (`oa`). The timing attacker
skips the trials of utterances the aligner could not align (10 of the 997 target trials for B2).

## EER overview

Two questions are asked of every attacker and system. *Does the attack work?* The EER is significantly below 50 %.
*Does the defense hold?* The EER is equivalent to chance. A difference from chance that is not significant is not
evidence of equivalence, so the second question needs an equivalence test of its own.

`eer_statistics.py` computes for every run the EER, its 90 % confidence interval (bootstrap over the enrollment
speakers), a one-sided test of EER < 50 % and an equivalence test (TOST) of 45 % < EER < 55 %; both p-values are
Holm-corrected over the runs. The gray band of the figure marks chance ± 5 points.

```bash
python -m evaluation.privacy.analysis.eer_statistics --runs runs.tsv --out eer.tsv
python -m evaluation.privacy.analysis.visualization eer --out eer.png \
    --values evaluation/privacy/analysis/tables/eer_track1_test.tsv --label 'Anonymization system (Track 1, libri_test)'
```

![EER of the three attackers, Track 1 libri_test](figures/eer_track1_test.png)

`*`: the attack works. `≈`: the EER is equivalent to chance. Hollow marker: neither, the result is inconclusive.

All three attacks work against original data and against B2 to B5 and kNN-VC. The ASV EER rises from 2 % on
original data to 23–30 % for B3, B4, B5 and the ASR+TTS cascade. The text attacker stays at 35–36 % for every
system: none of them changes what is said. The timing attacker stays between 29 % and 32 % for B2 to B5 and at 23 %
for kNN-VC, close to the 21 % on original data. Only the ASR+TTS cascade, which generates new durations, brings one
attacker near chance (timing, 47.6 %, interval 45.1–50.6); this is not significantly below 50 %, and it is not shown
to be equivalent to chance either. No system is equivalent to chance for any attacker.

## Relation of the attackers

### Which attackers link the same target trials

`overlap.py` takes the decisions of the attackers: every attacker accepts a target trial when its score is above its
EER threshold. The target trials all attackers scored are divided by the set of attackers that accept them. A trial
linked by one attacker alone is what this attacker adds to the others; the trials linked by none are what is left to
a defense once the attackers are combined.

```bash
python -m evaluation.privacy.analysis.overlap --runs runs.tsv --out overlap.tsv
python -m evaluation.privacy.analysis.visualization overlap --out overlap.png \
    --values evaluation/privacy/analysis/tables/overlap_track1_test.tsv
```

![Target trials by the attackers that link them, Track 1 libri_test](figures/overlap_track1_test.png)

Share of the target trials in percent ([tables/overlap_track1_test.tsv](tables/overlap_track1_test.tsv)). On
original data 1 % of the target trials escape all three attackers. For B3, B4 and B5 the ASV attacker alone links
6–7 % of the target trials, the text attacker alone 5–6 % and the timing attacker alone 5–7 %: each attacker reaches
trials the other two miss, and 5–8 % escape all three although every single EER is between 24 % and 35 %. For the
ASR+TTS cascade 10 % escape all three.

### Association of the scores

`association.py` takes the scores: rho_dc is the Spearman correlation between the scores of two attackers on the
nontarget trials, after the mean of each enrollment speaker and of each trial utterance has been removed from both.
A value near zero means that the two attackers confuse different trials; a high value means that they rely on the
same information.

```bash
python -m evaluation.privacy.analysis.association --runs runs.tsv --out association.tsv
python -m evaluation.privacy.analysis.visualization pairs --out pairs.png \
    --values evaluation/privacy/analysis/tables/association_track1_test.tsv \
    --label 'Anonymization system (Track 1, libri_test)'
```

![Association of every pair of attackers, Track 1 libri_test](figures/association_pairs_track1_test.png)

The text attacker has about the same low association with the timing attacker for every system (0.11–0.17). The ASV
attacker and the timing attacker are associated (0.23–0.47) as long as the durations of the original speech are kept;
for the ASR+TTS cascade the association is gone (−0.13). The association of the ASV attacker with the text attacker
grows from 0.13 on original data to 0.30–0.41 for B3, B5 and the ASR+TTS cascade: with little of the voice left, the
ASV model fine-tuned on anonymized speech moves towards the content.

On original data, test sets of both tracks ([tables/association_original_test.tsv](tables/association_original_test.tsv)):

![Association of every pair of attackers on original data](figures/association_pairs_original_test.png)

The ASV attacker and the timing attacker agree on which nontarget trials are hard (0.22–0.50); the text attacker is
nearly unrelated to both in Track 2.

`visualization.py association` compares the pretrained with the fine-tuned (semi-informed) ASV model of each system
(table with the columns `system, language, pretrained, fine_tuned`; the row of the system `original` gives the dashed
line):

```bash
python -m evaluation.privacy.analysis.visualization association --out rho_dc.png \
    --values evaluation/privacy/analysis/tables/association_asv_text_track1_test.tsv \
    --label 'ASV-text association ($\rho_{\mathrm{dc}}$), libri_test; dashed: original speech'
```

![ASV-text association, Track 1 libri_test](figures/association_asv_text_track1_test.png)

## Word importance of the text attacker

Which words a decision of the text attacker depends on is shown by `text_attacker/tools/word_importance.py`; see the
[text attacker README](../text_attacker/README.md#which-words-drive-a-decision).

![Word importance of six target trials of libri_dev](../text_attacker/figures/word_importance.svg)
