import torch
from torch.utils.data import DataLoader,random_split
from utils import collate_fn,read_conllu_limited,build_vocab,build_tag_vocab,train_one_epoch,validate
from Dataset import PosDataset
from model import Tagger
from torch.utils.tensorboard import SummaryWriter

PATH="nerus_lenta.conllu"
NUM_SENTENCE=100000
NUM_EPOCHS=40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LR=(1e-4)*3
PAD = "<PAD>"
UNK = "<UNK>"
PAD_TAG = "<PAD>"
WEIGHT=1e-4

train_sent, train_tags = read_conllu_limited(PATH,NUM_SENTENCE)

word2id = build_vocab(train_sent, min_freq=1)
tag2id = build_tag_vocab(train_tags)

train_dataset = PosDataset(train_sent, train_tags, word2id, tag2id)
val_size=int(0.15 * len(train_dataset))
train_size=len(train_dataset)-val_size
train_set, val_set = random_split(train_dataset, [train_size, val_size])
train_loader = DataLoader(
    train_set,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn,num_workers=2
)

val_loader = DataLoader(
    val_set,
    batch_size=32,
    shuffle=False,
    collate_fn=collate_fn,num_workers=2
)


def main():
    model=Tagger(vocab_size=len(word2id),emb_dim=32,hidden_size=128,num_tags=len(tag2id))
    print(len(tag2id))
    optimizer=torch.optim.AdamW(params=model.parameters(),lr=LR,weight_decay=WEIGHT)
    loss_fn=torch.nn.CrossEntropyLoss(ignore_index=0)
    model = model.to(DEVICE)

    writer = SummaryWriter(f"runs_first_model drop =0.07   100000 emb dim=32 hs=128")
    for epoch in range(NUM_EPOCHS):
        train_loss=train_one_epoch(train_loader,model,optimizer,loss_fn,DEVICE)
        vall_loss,vall_acc=validate(val_loader,model,loss_fn,DEVICE)
        print(f"Epoch {epoch}: train={train_loss:.4f} val={vall_loss:.4f} val_acc={vall_acc:.4f}")
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", vall_loss, epoch)
        writer.add_scalar("Accuracy/val", vall_acc, epoch)
    writer.close()


if __name__ == "__main__":
    main()
