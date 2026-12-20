"""ListMLE до последнего положительного примера. Нули между собой не упорядочиваем."""
import numpy as np
import torch
from torch import nn

from .slices import training_rows

SEEDS = (42, 7, 17)
EPOCHS = 9


def network():
    return nn.Sequential(nn.Linear(61, 64), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))


def transform(x):
    a = torch.from_numpy(x)
    return a.sign() * a.abs().log1p()


def train(x, y, sizes, seed):
    torch.set_num_threads(3)
    if not len(sizes) or min(sizes) < 1 or max(sizes) > 100 or sum(sizes) != len(y) or len(y) != len(x):
        raise ValueError('Неверные границы запросов при обучении ListMLE')
    torch.manual_seed(seed)
    z = transform(x)
    mean, scale = z.mean(0), z.std(0).clamp_min(.01)
    z.sub_(mean).div_(scale).clamp_(-6,6)
    sizes = torch.from_numpy(sizes)
    offsets = torch.arange(100)[None,:]
    valid = offsets < sizes[:,None]
    ix = (sizes.cumsum(0)-sizes)[:,None]+offsets
    ix[~valid] = 0
    hits = torch.from_numpy(y.copy())[ix].bool() & valid
    if not hits.any(1).all():
        raise ValueError('В обучающей группе нет ни одной цели')
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for epoch in range(EPOCHS):
        model.train()
        for batch in torch.randperm(len(sizes)).split(128):
            h = hits[batch]
            logits = model(z[ix[batch]]).squeeze(-1).masked_fill(~valid[batch], -1e4)
            # Случайная перестановка равнозначных контактов при фиксированном seed.
            order = (h.float()+torch.rand_like(logits)).argsort(descending=True)
            ranked = logits.gather(1, order)
            denom = torch.logcumsumexp(ranked.flip(1), dim=1).flip(1)
            loss = (((denom-ranked)*h.gather(1, order)).sum(1)/h.sum(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print('epoch',epoch+1,flush=True)
    model.eval()

    @torch.no_grad()
    def predict(x):
        return np.concatenate([model(((transform(x[i:i+16384])-mean)/scale).clamp(-6,6))
                               .flatten().numpy() for i in range(0,len(x),16384)])
    return predict


def fit_ensemble(path):
    rows, sizes, _ = training_rows(path, True)
    print('ListMLE', len(sizes), 'queries', len(rows), 'pairs', flush=True)
    x = rows['x'].copy()
    models = [train(x, rows['label'], sizes, seed) for seed in SEEDS]

    def predict(batch):
        values = [model(batch) for model in models]
        return np.mean(values, axis=0, dtype=np.float64)
    return predict
