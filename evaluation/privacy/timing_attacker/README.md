# Timing attacker

An additional attacker for the privacy evaluation: speaker verification from phone durations only. It answers the
question: *how well can trial utterances be linked to enrollment speakers from the way the speech is timed, without
the voice and without regard to what is said?*

The attacker follows N. Tomashenko et al., "Analysis of speech temporal dynamics in the context of speaker
verification and voice anonymization" (ICASSP 2025). The privacy metric is the EER, computed on the official
enrollment and trial data with the same trial lists and the same scoring as the ASV evaluation.

## How it works

1. A forced alignment (Montreal Forced Aligner, MFA) gives the phone sequence of an utterance and the duration of
   every phone. Silences are removed.
2. Every phone is a one-hot vector scaled by its duration in frames of 10 ms. An ECAPA-TDNN over the phone positions
   maps the sequence to a 128-dimensional speaker embedding.
3. The embedding of an enrollment speaker is the mean of the embeddings of the speaker's enrollment utterances.
4. A trial score is the cosine similarity between the enrollment speaker embedding and the trial embedding; the
   metric is the EER.

The models are trained on original (not anonymized) data, one per corpus and language (dataset prefix):

| Model | Used for | Training data | Speakers | MFA acoustic model and dictionary | Phones |
|---|---|---|---|---|---|
| `libri` | Track 1, `libri_*` | LibriSpeech train-clean-360 | 921 | `english_us_arpa` | 69 |
| `en` | Track 2, `en_*` | Track 2 `train_english` (MLS) | 3930 | `english_us_arpa` | 69 |
| `de` | Track 2, `de_*` | Track 2 `train_german` (MLS) | 176 | `german_mfa` | 52 |
| `es` | Track 2, `es_*` | Track 2 `train_spanish` (MLS) | 86 | `spanish_mfa` | 42 |
| `fr` | Track 2, `fr_*` | Track 2 `train_french` (MLS) | 142 | `french_mfa` | 43 |

## Usage

1. Install the recipe and download the data of the track as described in the main [README](../../../README.md).

2. Install MFA in an environment of its own and download the models of the language
   (see https://montreal-forced-aligner.readthedocs.io):
```sh
mfa model download acoustic english_us_arpa
mfa model download dictionary english_us_arpa
mfa model download g2p english_us_arpa
```

3. Download the five models (375 MB) to `exp/timing_attacker/models/`: ```./01_download_timing_attacker.sh```

4. Compute the phone durations of a data directory, here `libri_dev_enrolls` (repeat for every enrollment and trial
   directory):
```sh
python -m evaluation.privacy.timing_attacker.tools.phone_durations prepare --data_dir data/libri_dev_enrolls \
    --corpus_dir exp/timing_attacker/mfa/libri_dev_enrolls/corpus
mfa align exp/timing_attacker/mfa/libri_dev_enrolls/corpus english_us_arpa english_us_arpa \
    exp/timing_attacker/mfa/libri_dev_enrolls/aligned --g2p_model_path english_us_arpa \
    --output_format csv --beam 40 --retry_beam 400 --clean
python -m evaluation.privacy.timing_attacker.tools.phone_durations collect --data_dir data/libri_dev_enrolls \
    --aligned_dir exp/timing_attacker/mfa/libri_dev_enrolls/aligned --alignment_dir exp/timing_attacker/alignment
```

5. Run the timing attacker on original data:
```sh
python run_timing_attacker.py --config configs/track1/eval_timing.yaml
python run_timing_attacker.py --config configs/track2/eval_timing.yaml
```

6. Run the timing attacker on an anonymization system. Align its anonymized trial directories
   (e.g. `data/libri_dev_trials_mixed_mcadams`) as in step 4, then:
```sh
python run_timing_attacker.py --config configs/track1/eval_timing.yaml \
    --overwrite '{"anon_data_suffix": "_mcadams", "scenarios": ["oo", "oa"]}'
```

> [!IMPORTANT]
> * MFA is not part of the recipe.
> * Use `run_timing_attacker.py`, not `run_evaluation.py`: the timing attacker is not a step of the official
>   evaluation script.

> [!NOTE]
> * `phone_durations prepare` links the audio file each line of `wav.scp` names, as in the challenge data (one file
>   per utterance). The transcripts given to the aligner are the `text` files of the data directories, also for
>   anonymized data.
> * `phone_durations collect` writes `exp/timing_attacker/alignment/<data directory>/phone_durations` with one line
>   per aligned utterance, `<utt> <phone> <seconds> <phone> <seconds> ...`. Any aligner can be used in place of MFA
>   as long as it writes this file with the phone set of the model (`model.json`).
> * The embeddings of each data directory are stored; `--force_compute True` recomputes them (needed after the
>   alignment of a directory has changed).

## Attack scenarios

The scenarios are those of the ASV evaluation, `[enrollment][trial]` with `o` for original and `a` for anonymized
data:

| Scenario | Enrollment | Trial |
|----------|------------|-------|
| `oo` | original | original |
| `oa` | original | anonymized |
| `aa` | anonymized | anonymized |

> [!NOTE]
> The models are trained on original data in all scenarios. An utterance MFA cannot align has no embedding; its
> trials are skipped and counted in a warning, as trials without audio are in the ASV evaluation.

## Results

The results will be generated in `./exp/timing_attacker/results/<track>/`:
* Summary results (one row per dataset and scenario): `results<anon_data_suffix>.csv`
* Scores (enrollment speaker, trial utterance, score): `<enrolls>-<trials>/scores`
* EER: `<enrolls>-<trials>/EER`
* Stored embeddings: `cosine_out/emb_timing/<directory>/utt-level/`

The names of the enrollment and trial directories carry `<anon_data_suffix>` where the scenario uses anonymized
data. Columns of the csv: the row index, then `dataset, split, gender, enrollment, trial, EER`, as in the ASV
evaluation.

> [!NOTE]
> Nothing is written to `data/`, to the ASV, ASR or SER result directories, or to `exp/results_summary`.

#### Reference results
EER (%) of the released models, official trial lists of September 1, 2026
([reference/eer_reference.tsv](reference/eer_reference.tsv), with the number of scored trials):

| Dataset, original data (`oo`) | dev | test |
|-------------------------------|-----|------|
| Track 1, LibriSpeech | 25.96 | 21.16 |
| Track 2, English | 20.40 | 20.96 |
| Track 2, German | 26.24 | 22.10 |
| Track 2, Spanish | 15.53 | 15.43 |
| Track 2, French | 30.46 | 26.88 |

Track 1 with anonymized trial data (`oa`):

| Anonymization system | dev | test |
|----------------------|-----|------|
| B2 | 36.69 | 32.42 |
| B3 | 34.79 | 30.92 |
| B4 | 31.68 | 29.09 |
| B5 | 36.74 | 32.48 |

> [!NOTE]
> The anonymized Track 2 data have not been evaluated.

## What the EER measures

The durations depend on the speaker and on the text. Enrollment and trial utterances of a speaker often come from the
same book, in Track 2 from the same recording, read at one sitting; the attacker is rewarded for recognizing this
reading as much as the speaker. The alignment uses the reference transcripts, which an attacker has to obtain or
replace by automatic transcripts. An anonymization system that keeps the durations of the original speech leaves this
EER where it is on original data (`oo`).

## Code

| Module | Content |
|---|---|
| `model.py` | the ECAPA-TDNN over phone durations |
| `extraction.py` | embeddings from the phone durations of a data directory; stands in for the `SpeakerExtraction` of the ASV evaluation |
| `evaluate_timing_attacker.py` | the evaluation loop; `TimingASV` is the `ASV` class of the ASV evaluation with the timing embeddings |
| `tools/phone_durations.py` | corpus for MFA, phone durations from its output |
| `reference/` | reference EERs |

> [!NOTE]
> Trial lists, cosine scores, score files and EER are those of the ASV evaluation (`ASV.eer_compute`), and the
> enrollment embeddings are averaged per speaker by its `SpeakerEmbeddings`.

Tests (no download, no GPU): ```python -m unittest evaluation.privacy.timing_attacker.tests.test_timing_attacker```
