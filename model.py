
import torch
import torch.nn as nn


class MyLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.U = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.drop=nn.Dropout(0.07)
        self.reset_parameters()

    def reset_parameters(self):
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x_t, h_prev, c_prev):
        x_t=self.drop(x_t)
        gates = self.W(x_t) + self.U(h_prev)
        f, i, g, o = gates.chunk(4, dim=1)
        f = torch.sigmoid(f)
        i = torch.sigmoid(i)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)

        return h_t, c_t



class MyLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = MyLSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x, mask=None):
        B, T, E = x.size()
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.hidden_size, device=x.device)

        outputs = []

        for t in range(T):
            h, c = self.cell(x[:, t, :], h, c)

            if mask is not None:
                m = mask[:, t].unsqueeze(1)
                h = h * m + outputs[-1] * (~m) if outputs else h * m
                c = c * m + c * (~m)

            outputs.append(h)

        return torch.stack(outputs, dim=1)
class BidirLSTM(nn.Module):
    def __init__(self,input_size,hidden_size):
        super().__init__()
        self.Forward=MyLSTM(input_size,hidden_size)
        self.Backward=MyLSTM(input_size,hidden_size)
        self.hidde_size=hidden_size

    def forward(self,x,mask=None):
        out_f=self.Forward(x,mask)

        x_rev=torch.flip(x,dims=[1])

        if mask is not None:
            mask_rev=torch.flip(mask,dims=[1])
        else:
            mask_rev=None
        out_b=self.Backward(x_rev,mask_rev)
        out_b = torch.flip(out_b, dims=[1])
        return torch.cat((out_f, out_b), dim=-1)

class Tagger(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size, num_tags):
        super().__init__()
        self.Embeding=nn.Embedding(vocab_size,emb_dim,padding_idx=0)
        self.lstm=BidirLSTM(emb_dim,hidden_size)
        self.fc=nn.Linear(hidden_size*2,num_tags)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size*2,
            num_heads=4,
            batch_first=True
        )
    def forward(self,x,mask=None):
        mask=(x!=0)
        emb=self.Embeding(x)
        lstm_out=self.lstm(emb,mask)
        attn_out, _ = self.attn(
            lstm_out,
            lstm_out,
            lstm_out,
            key_padding_mask=~mask
        )
        tags=self.fc(attn_out)
        return tags
'''
B = 4   # batch
T = 7   # длина последовательности
V = 100 # размер словаря

model = Tagger(
    vocab_size=V,
    emb_dim=32,
    hidden_size=64,
    num_tags=10
)

x = torch.randint(0, V, (B, T))

logits = model(x)

print("Input shape:", x.shape)
print("Output shape:", logits.shape)
'''