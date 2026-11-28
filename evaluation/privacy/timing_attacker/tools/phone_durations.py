"""Phone durations of a data directory with the Montreal Forced Aligner (MFA).

    prepare   writes the corpus MFA aligns: <corpus_dir>/<speaker>/<utt>.<ext> (a link to the audio file of wav.scp)
              and <utt>.lab (the transcript); an existing <corpus_dir> is emptied first
    collect   reads the alignments MFA wrote with --output_format csv and writes
              <alignment_dir>/<data directory name>/phone_durations, one line per aligned utterance:
              <utt> <phone> <seconds> <phone> <seconds> ...

Example (see ../README.md for the MFA models of each language):
    python -m evaluation.privacy.timing_attacker.tools.phone_durations prepare --data_dir data/libri_dev_enrolls \
        --corpus_dir exp/timing_attacker/mfa/libri_dev_enrolls/corpus
    mfa align exp/timing_attacker/mfa/libri_dev_enrolls/corpus english_us_arpa english_us_arpa \
        exp/timing_attacker/mfa/libri_dev_enrolls/aligned --g2p_model_path english_us_arpa \
        --output_format csv --beam 40 --retry_beam 400 --clean
    python -m evaluation.privacy.timing_attacker.tools.phone_durations collect --data_dir data/libri_dev_enrolls \
        --aligned_dir exp/timing_attacker/mfa/libri_dev_enrolls/aligned --alignment_dir exp/timing_attacker/alignment
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import pandas as pd

from utils import create_clean_dir, read_kaldi_format, save_kaldi_format

SILENCE = ('', '<eps>', 'sil', 'sp', 'spn')


def prepare(data_dir, corpus_dir):
    wav_scp = read_kaldi_format(data_dir / 'wav.scp')
    utt2spk = read_kaldi_format(data_dir / 'utt2spk')
    text = read_kaldi_format(data_dir / 'text', values_as_string=True)
    create_clean_dir(corpus_dir)
    for utt, wav in wav_scp.items():
        speaker_dir = corpus_dir / utt2spk[utt]
        speaker_dir.mkdir(parents=True, exist_ok=True)
        (speaker_dir / f'{utt}{Path(wav).suffix}').symlink_to(Path(wav).resolve())
        (speaker_dir / f'{utt}.lab').write_text(text[utt], encoding='utf-8')


def collect(data_dir, aligned_dir, alignment_dir):
    durations = {}
    for csv_file in sorted(aligned_dir.glob('*/*.csv')):
        phones = pd.read_csv(csv_file, keep_default_na=False)
        phones = phones[(phones['Type'] == 'phones') & ~phones['Label'].isin(SILENCE)]
        if len(phones) > 0:  # an alignment may hold silence only
            durations[csv_file.stem] = [x for phone, begin, end in zip(phones['Label'], phones['Begin'], phones['End'])
                                        for x in (phone, f'{end - begin:.4f}')]
    out_dir = alignment_dir / data_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_kaldi_format(durations, out_dir / 'phone_durations')
    print(f'{out_dir / "phone_durations"}: {len(durations)} utterances')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['prepare', 'collect'])
    parser.add_argument('--data_dir', required=True, type=Path)
    parser.add_argument('--corpus_dir', type=Path)
    parser.add_argument('--aligned_dir', type=Path)
    parser.add_argument('--alignment_dir', type=Path)
    args = parser.parse_args()

    if args.step == 'prepare':
        prepare(args.data_dir, args.corpus_dir)
    else:
        collect(args.data_dir, args.aligned_dir, args.alignment_dir)
