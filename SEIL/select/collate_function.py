import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):
    actions, images, labels = zip(*batch)
    # The encoder adds one token only when the image branch is active.
    lengths = [len(seq) for seq in actions]
    actions = [torch.as_tensor(a, dtype=torch.float32) for a in actions]
    padded = pad_sequence(actions, batch_first=True)
    images = torch.stack(images)
    mask = torch.arange(padded.size(1))[None, :] < torch.tensor(lengths)[:, None]
    return padded, images, torch.tensor(labels, dtype=torch.long), mask, lengths
