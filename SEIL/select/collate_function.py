from torch.nn.utils.rnn import pad_sequence
import torch

def collate_fn(batch):
    actions,imgs, labels = zip(*batch)
    lengths = [(seq.shape[0])+1 for seq in actions]
    actions = [torch.as_tensor(a, dtype=torch.float32) for a in actions]
    padded_seq = pad_sequence(actions, batch_first=True, padding_value=0.0) 
    imgs = torch.stack([torch.as_tensor(i,dtype=torch.float32) for i in imgs], dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    
    mask = torch.arange(padded_seq.size(1))[None, :].to(padded_seq.device) < torch.tensor(lengths)[:, None].to(padded_seq.device)
    return padded_seq,imgs, labels,mask,lengths