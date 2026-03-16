from torch.utils.data import Dataset
import torch

PAD = "<PAD>"
UNK = "<UNK>"
PAD_TAG = "<PAD>"

class PosDataset(Dataset):
    def __init__(self, sentences, tags, word2id, tag2id):
        self.sentences = sentences
        self.tags = tags
        self.word2id = word2id
        self.tag2id = tag2id

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        words = self.sentences[idx]
        pos_tags = self.tags[idx]

        word_ids = [
            self.word2id.get(w, self.word2id[UNK])
            for w in words
        ]

        tag_ids = [
            self.tag2id[t]
            for t in pos_tags
        ]

        return torch.tensor(word_ids), torch.tensor(tag_ids)