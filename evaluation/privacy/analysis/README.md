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
| [Relation of the attackers](#relation-of-the-attackers) | How are two attackers related, and what does a second attacker add? | `visualization.py scatter`, `fusion.py`, `overlap.py`, `association.py` |

Each tool takes a list of runs, a tab-separated file with the columns `system, attacker, trials, scores` (one line
per attacker and system with its trial list and its `scores` file), and writes a table; `visualization.py` draws
the figures. `scores.py` reads the score files and computes the EER for all of them.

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

`visualization.py scatter` shows the scores of every pair of attackers on the same trials, one row per pair and one
column per system; `--values` is here the list of runs.

```bash
python -m evaluation.privacy.analysis.visualization scatter --values runs.tsv --out scatter.png
```

![Scores of every pair of attackers, Track 1 libri_test](figures/scatter_track1_test.png)

How to read a panel, with two reference examples (ASV and timing attacker):

![Two reference panels: related and unrelated attackers](figures/scatter_howto.png)

- One point per trial: its score for one attacker on the horizontal axis, for the other on the vertical axis. Gray
  is the density of the nontarget trials (darker = more trials), the points are the target trials.
- The ellipses are a Gaussian fitted to each of the two clouds: solid 1 sigma, dashed 2 sigma, `+` the mean. r is
  the Pearson correlation of each cloud.
- **Tilted ellipses (reference 1, B3)**: a trial with a high score for one attacker tends to have a high score for
  the other. The two attackers rely on the same information.
- **Upright ellipses (reference 2, ASR+TTS)**: the score of one attacker says nothing about the score of the other.
  The two attackers are unrelated.
- The distance between the two ellipses along an axis is how well the attacker of this axis separates target from
  nontarget trials. In reference 2 the ellipses are apart only vertically: the ASV attacker separates them, the
  timing attacker does not.
- The dotted lines are the EER thresholds of the two attackers. They divide the trials into four parts: accepted by
  both attackers (upper right), by one alone (upper left, lower right), by none (lower left). In reference 1, 58 %
  of the target trials are accepted by both attackers and 14 % by none; in reference 2, 39 % and 17 %.

Three systems are shown: original data, B3, which keeps the durations of the original speech, and the ASR+TTS
cascade, which generates new durations. The list of runs decides which systems and attackers are drawn.

ASV and timing (second row) are related as long as the durations of the original speech are kept: both ellipses are
tilted on original data and for B3 (r of the target trials 0.55 and 0.44). For the ASR+TTS cascade the ellipses are
upright (0.12) and the timing attacker no longer separates the two clouds. ASV and text (first row) are weakly
related on original data (0.22); the relation grows to 0.29 for B3 and 0.41 for the ASR+TTS cascade, while the two
clouds of the ASV attacker move together. Text and timing (third row) are weakly related for all three (0.16–0.23),
and neither separates the two clouds well alone.

### Further tables

`fusion.py` fuses the scores of two or of all three attackers (a linear fusion, fitted on the evaluated trials) and
gives the EER of the best single attacker, of the fusion, and of the same fusion after the scores of each attacker
have been paired at random within the target and within the nontarget trials, which removes their relation
([tables/fusion_track1_test.tsv](tables/fusion_track1_test.tsv)). On original data, B2 and kNN-VC the fusion does not
improve on the ASV attacker. For B3, B4 and B5 all three attackers together lower its EER by 2.7–3.4 points (B4:
23.7 → 20.2); unrelated attackers would lower it by 6.6–7.9 points.

`overlap.py` divides the target trials by the set of attackers that accept them, each at its own EER threshold
([tables/overlap_track1_test.tsv](tables/overlap_track1_test.tsv)). The target trials no attacker accepts are 1 % on
original data, 5–8 % for B3, B4 and B5 and 10 % for the ASR+TTS cascade.

`association.py` gives rho_dc for every pair of attackers: the Spearman correlation of their scores on the nontarget
trials after the mean of each enrollment speaker and of each trial utterance has been removed from both
([tables/association_track1_test.tsv](tables/association_track1_test.tsv); original data with the reference
transcripts as trial text, test sets of both tracks:
[tables/association_original_test.tsv](tables/association_original_test.tsv)). The association of the ASV attacker
with the text attacker grows from 0.13 on original data to 0.30–0.41 for B3, B5 and the ASR+TTS cascade.
`visualization.py association` compares the pretrained with the fine-tuned (semi-informed) ASV model of each system
(a table put together from two tables of `association.py`, with the columns `system, language, pretrained, fine_tuned`; the row of the system `original` gives the dashed
line):

```bash
python -m evaluation.privacy.analysis.association --runs runs.tsv --out association.tsv
python -m evaluation.privacy.analysis.visualization association --out rho_dc.png \
    --values evaluation/privacy/analysis/tables/association_asv_text_track1_test.tsv \
    --label 'ASV-text association ($\rho_{\mathrm{dc}}$), libri_test; dashed: original speech'
```

![ASV-text association, Track 1 libri_test](figures/association_asv_text_track1_test.png)

## Word importance of the text attacker

Which words a decision of the text attacker depends on is shown by `text_attacker/tools/word_importance.py`; see the
[text attacker README](../text_attacker/README.md#which-words-drive-a-decision).

![Word importance of six target trials of libri_dev](../text_attacker/figures/word_importance.svg)
