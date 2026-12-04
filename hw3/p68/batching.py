"""Single-GPU batches with a cap on padded input positions."""
import torch
from transformers.trainer_pt_utils import get_length_grouped_indices


class TokenBudgetBatches:
    def __init__(self, lengths, budget, seed):
        if not lengths or budget < max((n + 7) // 8 * 8 for n in lengths):
            raise ValueError("Token budget must fit the longest padded block")
        self.seed = seed
        self.epoch = 0
        self.batches = []
        generator = torch.Generator().manual_seed(seed)
        # Use the same length-grouped sample order as the CPU budget simulation.
        order = get_length_grouped_indices(lengths, 16, generator=generator)
        batch, longest = [], 0
        for idx in order:
            width = (lengths[idx] + 7) // 8 * 8
            if batch and (len(batch) + 1) * max(longest, width) > budget:
                self.batches.append(batch)
                batch, longest = [], 0
            batch.append(idx)
            longest = max(longest, width)
        if batch:
            self.batches.append(batch)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        # Stable membership keeps the scheduler and epoch checkpoints aligned.
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        for idx in torch.randperm(len(self), generator=generator).tolist():
            yield self.batches[idx]
