"""Speaker embeddings from the phone durations of a data directory.

TimingExtraction stands in for the SpeakerExtraction of the ASV evaluation, so that the scoring of
``evaluation.privacy.asv.asv.ASV`` runs on phone durations. The durations of the data directory ``<name>`` are read
from ``<alignment_dir>/<name>/phone_durations`` with one utterance per line:
    <utt> <phone> <seconds> <phone> <seconds> ...
"""
from collections import defaultdict

import torch

from ..asv.speaker_embeddings import SpeakerEmbeddings
from .model import FRAME_SECONDS
from utils import read_kaldi_format, setup_logger

logger = setup_logger(__name__)


class TimingExtraction:

    def __init__(self, model, phones, alignment_dir, results_dir, batch_size=64, force_compute=False):
        """
        Args:
            model: DurationECAPA
            phones: phone inventory of the model
            alignment_dir: directory with the phone durations of every data directory
            results_dir: where the embeddings of each data directory are stored
        """
        self.model = model
        self.phone2id = {phone: i for i, phone in enumerate(phones)}
        self.alignment_dir = alignment_dir
        self.results_dir = results_dir
        self.batch_size = batch_size
        self.force_compute = force_compute
        self.extracted = {}  # data directory -> embeddings of this run

    def read_durations(self, dataset_path):
        """Phone ids and durations in frames of the aligned utterances of a data directory."""
        durations = {}
        for utt, row in read_kaldi_format(self.alignment_dir / dataset_path.name / 'phone_durations').items():
            ids = torch.tensor([self.phone2id[phone] for phone in row[0::2]])
            frames = torch.tensor([float(seconds) for seconds in row[1::2]]) / FRAME_SECONDS
            durations[utt] = (ids, torch.floor(frames + 0.5).clamp_min(1))
        return durations

    @torch.inference_mode()
    def embed(self, durations):
        device = next(self.model.parameters()).device
        by_length = defaultdict(list)  # a batch holds utterances with the same number of phones, so there is no padding
        for utt, (ids, _) in durations.items():
            by_length[len(ids)].append(utt)
        utts, vectors = [], []
        for same_length in by_length.values():
            for start in range(0, len(same_length), self.batch_size):
                batch = same_length[start:start + self.batch_size]
                ids = torch.stack([durations[utt][0] for utt in batch]).to(device)
                frames = torch.stack([durations[utt][1] for utt in batch]).to(device)
                utts.extend(batch)
                vectors.append(self.model(ids, frames).cpu())
        return utts, torch.cat(vectors)

    def extract_speakers(self, dataset_path, emb_level='utt'):
        if dataset_path not in self.extracted:
            results_dir = self.results_dir / dataset_path.name / 'utt-level'
            embeddings = SpeakerEmbeddings(vec_type='timing', emb_level='utt')
            if (results_dir / 'speaker_vectors.pt').exists() and not self.force_compute:
                logger.info('No speaker extraction necessary; load existing embeddings instead...')
                embeddings.load_vectors(results_dir)
            else:
                durations = self.read_durations(dataset_path)
                logger.info(f'Extract embeddings of {len(durations)} utterances')
                utts, vectors = self.embed(durations)
                utt2spk = read_kaldi_format(dataset_path / 'utt2spk')
                embeddings.set_vectors(identifiers=utts, vectors=vectors, speakers=[utt2spk[utt] for utt in utts],
                                       genders=[''] * len(utts))
                embeddings.save_vectors(results_dir)
            self.extracted[dataset_path] = embeddings.convert_to_spk_level() if emb_level == 'spk' else embeddings
        return self.extracted[dataset_path]
