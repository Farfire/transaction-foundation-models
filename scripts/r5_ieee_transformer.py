"""Transfer the IBM causal transformer to IEEE-CIS using past-only card proxies."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import r3_colab_train as source


def load_sequences(path, history):
    fields = ['TransactionID', 'TransactionDT', 'TransactionAmt', 'isFraud', 'card1', 'card2', 'card3', 'card5']
    df = pd.read_csv(path, usecols=fields).sort_values(['TransactionDT', 'TransactionID'], kind='stable').reset_index(drop=True)
    assert len(df) == 590540 and df.TransactionID.is_unique
    dt = df.TransactionDT.to_numpy()
    y = df.isFraud.to_numpy(np.float32)
    cut1, cut2 = np.quantile(dt, [.6, .8])
    train, val, test = dt < cut1, (dt >= cut1) & (dt < cut2), dt >= cut2
    assert dt[train].max() < dt[val].min() and dt[val].max() < dt[test].min()
    # Amount bins are learned only from the training period. Card fields are join keys only.
    edges = np.quantile(df.loc[train, 'TransactionAmt'].dropna(), np.linspace(0, 1, 8)[1:-1])
    amount = np.nan_to_num(df.TransactionAmt.to_numpy(), nan=0.0)
    tokens = np.searchsorted(edges, amount, side='right').astype(np.int64) + 5
    keys = ['card1', 'card2', 'card3', 'card5']
    complete = df[keys].notna().all(axis=1)
    group = df.loc[complete].groupby(keys, sort=False, dropna=False)
    events = np.zeros((len(df), history + 1, 12), dtype=np.int16)
    lengths = np.zeros(len(df), dtype=np.int64)
    # Collect strictly earlier timestamps only. Same-timestamp rows are dropped, not ordered by label or ID.
    for k in range(history, 0, -1):
        previous = group['TransactionID'].shift(k)
        earlier = group['TransactionDT'].shift(k)
        valid = previous.notna() & (earlier < df.loc[complete, 'TransactionDT'])
        rows = valid.index[valid.to_numpy()]
        lookup = df.set_index('TransactionID').index.get_indexer(previous.loc[rows].astype(np.int64))
        # Left alignment is required by the existing encoder interface.
        events[rows, lengths[rows], 0] = tokens[lookup]
        lengths[rows] += 1
    events[np.arange(len(df)), lengths, 0] = tokens
    lengths += 1
    assert events.shape[0] == len(y) and lengths.max() <= history + 1
    return events, lengths, y, train, val, test


class Classifier(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = source.build({'arch': 'causal', 'd': 256, 'hid': 512, 'layers': 4})
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.encoder.load_state_dict(state, strict=True)
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, events, lengths):
        return self.head(self.encoder.embed(events, lengths.cpu())).squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--history', type=int, default=16)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--max-minutes', type=int, default=100)
    args = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA GPU required'
    torch.manual_seed(42); np.random.seed(42)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    events, lengths, y, train, val, test = load_sequences(args.data, args.history)
    print('data prepared', flush=True)
    def loader(mask, shuffle):
        ds = TensorDataset(torch.from_numpy(events[mask].astype(np.int64)), torch.from_numpy(lengths[mask]), torch.from_numpy(y[mask]))
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle, num_workers=2, pin_memory=True)
    train_loader, val_loader, test_loader = loader(train, True), loader(val, False), loader(test, False)
    model = Classifier(args.checkpoint).cuda()
    opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': 1e-5}, {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    progress = {'status': 'running', 'epoch': 0, 'steps': 0, 'best_val_ap': None,
                'history': args.history, 'train_rows': int(train.sum()), 'val_rows': int(val.sum()), 'test_rows': int(test.sum()),
                'note': 'card tuple is a proxy, not a verified customer ID; amount-only adapter; timestamp ties excluded'}
    def save():
        f=args.output_dir/'progress.tmp'; f.write_text(json.dumps(progress, indent=2)); f.replace(args.output_dir/'progress.json')
    def evaluate(iterator, mask):
        model.eval(); scores=[]
        with torch.no_grad():
            for e,l,_ in iterator:
                scores.append(model(e.cuda(non_blocking=True), l).float().cpu().numpy())
        scores=np.concatenate(scores)
        return {'ap': float(average_precision_score(y[mask], scores)), 'roc_auc':float(roc_auc_score(y[mask], scores))}
    best=-1.0; save()
    for epoch in range(args.epochs):
        model.train()
        for e,l,labels in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss=loss_fn(model(e.cuda(non_blocking=True),l),labels.cuda(non_blocking=True))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            progress['steps']+=1
            if progress['steps'] % 25 == 0:
                save(); print('step',progress['steps'],flush=True)
            if progress['steps'] % 250 == 0:
                temp = args.output_dir/'latest.tmp'
                torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'progress': progress}, temp)
                temp.replace(args.output_dir/'latest.pt')
            if time.monotonic()-start > args.max_minutes*60:
                break
        metrics=evaluate(val_loader,val); progress['epoch']=epoch+1; progress['validation']=metrics
        if metrics['ap'] > best:
            best=metrics['ap']; progress['best_val_ap']=best
            torch.save(model.state_dict(),args.output_dir/'best.pt')
        save(); print('epoch',epoch+1,metrics,flush=True)
        if time.monotonic()-start > args.max_minutes*60: break
    model.load_state_dict(torch.load(args.output_dir/'best.pt',map_location='cuda',weights_only=True))
    progress['test']=evaluate(test_loader,test); progress['status']='complete'; save()
    (args.output_dir/'complete.flag').write_text('complete\n')
    print('complete', progress['test'],flush=True)


if __name__ == '__main__': main()
