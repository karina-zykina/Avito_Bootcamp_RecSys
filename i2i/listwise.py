"""ListMLE до последнего положительного примера. Нули между собой не упорядочиваем."""
import numpy as np
import torch
from torch import nn

from .runtime import WORK
from .slices import load

SEEDS = (42, 7, 17)
EPOCHS = 9


def network():
    return nn.Sequential(nn.Linear(61, 64), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))


def transform(x):
    a = torch.from_numpy(x)
    return a.sign() * a.abs().log1p()


def restore(path):
    torch.set_num_threads(3)
    state, mean, scale = torch.load(path, map_location='cpu', weights_only=True)
    model = network()
    model.load_state_dict(state)
    model.eval()

    @torch.no_grad()
    def predict(x):
        return np.concatenate([model(((transform(x[i:i+16384])-mean)/scale).clamp(-6,6))
                               .flatten().numpy() for i in range(0,len(x),16384)])
    return predict


def train(x, y, sizes, dest, seed=42, epochs=9):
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
    for epoch in range(epochs):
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
    torch.save((model.state_dict(), mean, scale), str(dest)+'.pt')
    return restore(str(dest)+'.pt'), dict(seed=seed, epochs=epochs, layers=[64,32], lr=.003, batch=128)


def fit_ensemble(path):
    # В валидации не исключаем запросы с пропущенными целями.
    rows, sizes, _, _ = load(path, True)
    keep = np.add.reduceat(rows['label'], np.cumsum(sizes) - sizes) > 0
    selected = np.repeat(keep, sizes)
    x, y = rows['x'][selected], rows['label'][selected]
    print('ListMLE', int(keep.sum()), 'queries', len(y), 'pairs', flush=True)
    del rows
    models = []
    for seed in SEEDS:
        model, _ = train(x, y, sizes[keep], WORK / f'listmle_seed{seed}', seed, EPOCHS)
        models.append(model)

    def predict(batch):
        values = [model(batch) for model in models]
        return np.mean(values, axis=0, dtype=np.float64)
    return predict
