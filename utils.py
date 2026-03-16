import os
import torch
from tqdm import tqdm
from collections import Counter
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    words, tags = zip(*batch)

    lengths = torch.tensor([len(w) for w in words])

    words_padded = pad_sequence(
        words,
        batch_first=True,
        padding_value=0
    )

    tags_padded = pad_sequence(
        tags,
        batch_first=True,
        padding_value=0
    )

    return words_padded, tags_padded, lengths


def read_conllu_limited(path, max_sentences=20000):
    sentences = []
    tags = []
    words = []
    pos_tags = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if words:
                    sentences.append(words)
                    tags.append(pos_tags)
                    words, pos_tags = [], []

                    if len(sentences) >= max_sentences:
                        break
                continue

            if line.startswith("#"):
                continue

            parts = line.split("\t")

            if "-" in parts[0] or "." in parts[0]:
                continue

            words.append(parts[1])
            pos_tags.append(parts[3])

    return sentences, tags

PAD = "<PAD>"
UNK = "<UNK>"
PAD_TAG = "<PAD>"

def build_vocab(sentences, min_freq=1):
    counter = Counter()
    for sent in sentences:
        counter.update(sent)

    word2id = {PAD: 0, UNK: 1}

    for word, freq in counter.items():
        if freq >= min_freq:
            word2id[word] = len(word2id)

    return word2id


def build_tag_vocab(tags):
    tag2id = {PAD_TAG: 0}

    for sent in tags:
        for tag in sent:
            if tag not in tag2id:
                tag2id[tag] = len(tag2id)

    return tag2id


def train_one_epoch(loader, model, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    loop = tqdm(loader, leave=False)
    for x, y,_ in loop:
        x = x.to(device)
        y = y.to(device)
        pred = model(x)
        pred = pred.reshape(-1, pred.shape[-1])
        y = y.reshape(-1)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    return total_loss / len(loader)


@torch.no_grad()
def validate(loader, model, loss_fn, device):
    model.eval()
    total_loss = 0
    correct=0
    total=0
    loop = tqdm(loader, leave=False)

    for x, y,_ in loop:
        x = x.to(device)
        y = y.to(device)


        pred = model(x)

        pred = pred.reshape(-1, pred.shape[-1])
        y = y.reshape(-1)
        loss = loss_fn(pred, y)

        total_loss += loss.item()
        predicted = torch.argmax(pred, dim=1)
        mask = (y != 0)
        correct += ((predicted == y) & mask).sum().item()
        total += mask.sum().item()


    return total_loss / len(loader),correct/total
'''
def save_epoch_checkpoint(model, optimizer, epoch, path):
    os.makedirs(path, exist_ok=True)
    file_path = os.path.join(path, f"epoch_{epoch}.pt")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, file_path)
def load_checkpoint(model, optimizer, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])


import pandas as pd
import os
def log_model_result(csv_path, model_name, epoch, value):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(columns=["epoch"])
    if epoch not in df["epoch"].values:
        df = pd.concat(
            [df, pd.DataFrame([{"epoch": epoch}])],
            ignore_index=True
        )
    if model_name not in df.columns:
        df[model_name] = None
    df.loc[df["epoch"] == epoch, model_name] = value
    df = df.sort_values("epoch")
    df.to_csv(csv_path, index=False)'''