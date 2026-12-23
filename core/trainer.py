"""The one training loop used by every paper in this repo.

Written once, with word2vec. Later papers change the batch, model or loss,
not this file.

The contract:
    batch = get_batch()          -> a tuple of tensors
    loss  = model.loss(*batch)   -> a scalar tensor
Anything that satisfies those two lines can be trained by `fit`.
"""
import torch


def fit(model, get_batch, optimizer, steps, max_grad_norm=None):
    """Run `steps` optimizer updates.

    Return a list of `steps` Python floats: the loss of each batch, measured
    before that step's update. If max_grad_norm is given, clip the global
    gradient norm to it before updating.
    """
    # TODO(you). Useful: torch.nn.utils.clip_grad_norm_, Tensor.item
    raise NotImplementedError
