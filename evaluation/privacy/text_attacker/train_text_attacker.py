"""Training of the heads of the text attacker.

The text encoder is frozen and only the head is trained, as a speaker
classifier. The encoder runs on every batch in training mode: its dropout
regularizes the head. 10 % of the utterances of each speaker are held out, and
the head of the epoch with the highest classification accuracy on them is kept.
"""
import json
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from speechbrain.nnet.losses import AdditiveAngularMargin, LogSoftmaxWrapper

from . import textnorm
from .evaluate_text_attacker import load_encoder
from .head import Head
from utils import read_kaldi_format, setup_logger

logger = setup_logger(__name__)


def split_utterances(utt2spk, seed, valid_fraction=0.1):
    """Training and validation utterances; each speaker has ``valid_fraction`` of its utterances, and at least one
    if it has more than one, in the latter."""
    rng = random.Random(seed)
    spk2utt = defaultdict(list)
    for utt, speaker in utt2spk.items():
        spk2utt[speaker].append(utt)
    train, valid = [], []
    for speaker in sorted(spk2utt):
        utts = sorted(spk2utt[speaker])
        rng.shuffle(utts)
        num_valid = max(1, round(valid_fraction * len(utts))) if len(utts) > 1 else 0
        valid.extend(utts[:num_valid])
        train.extend(utts[num_valid:])
    return train, valid


def train_head(name, params, encoder):
    """Train the head ``name`` and write it to its ``head_dir`` (head.safetensors and head.json)."""
    train_params = params['training']
    head_params = train_params['heads'][name]
    text = read_kaldi_format(head_params['train_text_dir'] / 'text', values_as_string=True)
    text = {utt: textnorm.normalize(transcript, head_params['hyp_norm']) for utt, transcript in text.items()}
    utt2spk = read_kaldi_format(head_params['train_data_dir'] / 'utt2spk')
    utt2spk = {utt: utt2spk[utt] for utt in text if text[utt]}  # utterances without a transcript are left out
    speakers = sorted(set(utt2spk.values()))
    speaker_ids = {speaker: i for i, speaker in enumerate(speakers)}
    train_utts, valid_utts = split_utterances(utt2spk, seed=train_params['seed'])
    logger.info(f'Head {name}: {len(speakers)} speakers, {len(train_utts)} training and {len(valid_utts)} '
                f'validation utterances')

    device = encoder.device
    max_length = train_params['max_length']
    valid_features = torch.from_numpy(encoder.pool([text[utt] for utt in valid_utts], max_length=max_length,
                                                   batch_size=train_params['batch_size'])).to(device)
    valid_labels = torch.tensor([speaker_ids[utt2spk[utt]] for utt in valid_utts], device=device)

    rng = random.Random(train_params['seed'])
    torch.manual_seed(train_params['seed'])
    head = Head(hidden=valid_features.shape[1], bottleneck=train_params['bottleneck'],
                embedding=train_params['embedding']).to(device)
    classifier = nn.Linear(train_params['embedding'], len(speakers), bias=False).to(device)
    aam = head_params['objective'] == 'aam-softmax'
    aam_loss = LogSoftmaxWrapper(AdditiveAngularMargin(margin=train_params['margin'], scale=train_params['scale']))
    parameters = list(head.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=train_params['lr'], weight_decay=train_params['weight_decay'])

    def classify(features):
        """Scores of the speakers: cosine to the speaker weights for aam-softmax, linear for softmax."""
        embeddings = head.embed(features)
        return F.linear(embeddings, F.normalize(classifier.weight, dim=-1)) if aam else classifier(embeddings)

    meta = {'name': name, 'backbone_id': str(params['backbone']), 'backbone_revision': params['backbone_revision'],
            'pooling': 'mean', 'max_length': max_length, 'hyp_norm': head_params['hyp_norm'],
            'hidden': valid_features.shape[1], 'bottleneck': train_params['bottleneck'],
            'embedding': train_params['embedding'], 'objective': head_params['objective'], 'speakers': len(speakers),
            'scale': train_params['scale'], 'margin': train_params['margin']}
    head_params['head_dir'].mkdir(parents=True, exist_ok=True)
    best_accuracy = -1
    for epoch in range(1, head_params['epochs'] + 1):
        head.train()
        encoder.model.train()  # the dropout of the frozen encoder regularizes the head
        epoch_loss = 0.0
        for _ in range(train_params['steps_per_epoch']):
            utts = rng.sample(train_utts, train_params['batch_size'])
            labels = torch.tensor([speaker_ids[utt2spk[utt]] for utt in utts], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                with torch.no_grad():
                    features = encoder.pool_batch([text[utt] for utt in utts], max_length=max_length)
                scores = classify(features).float()
            if aam:
                loss = aam_loss(scores.unsqueeze(1), labels.unsqueeze(1))
            else:
                loss = F.cross_entropy(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, train_params['max_grad_norm'])
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= train_params['steps_per_epoch']

        head.eval()
        encoder.model.eval()
        with torch.no_grad():
            accuracy = (classify(valid_features).argmax(-1) == valid_labels).float().mean().item()
        logger.info(f'Head {name}, epoch {epoch}: loss={epoch_loss:.3f}, validation accuracy={accuracy:.4f}')
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            save_file(head.state_dict(), str(head_params['head_dir'] / 'head.safetensors'))
            with open(head_params['head_dir'] / 'head.json', 'w', encoding='utf-8') as f:
                json.dump({**meta, 'epoch': epoch, 'validation_accuracy': accuracy}, f, indent=2)


def train_text_attacker(params, device):
    train_params = params['training']
    encoder = load_encoder(params, device)
    for name, head_params in train_params['heads'].items():
        if not head_params['head_dir'].exists() or train_params.get('retrain', True) is True:
            train_head(name, params, encoder)
        else:
            logger.info(f'Head {name} exists in {head_params["head_dir"]}; skip training')
