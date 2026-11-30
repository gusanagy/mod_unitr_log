import torch

try:
    from . import ingroup_inds_cuda
except ImportError:
    ingroup_inds_cuda = None
    print('Can not import ingroup indices, using torch fallback')

from torch.autograd import Function


def _ingroup_inds_fallback(group_inds: torch.Tensor) -> torch.Tensor:
    """Compute in-group running indices with pure PyTorch.

    For each element i, output[i] is the number of previous elements that
    share the same group id.
    """
    if group_inds.numel() == 0:
        return torch.empty_like(group_inds)

    orig_pos = torch.arange(group_inds.shape[0], device=group_inds.device, dtype=torch.int64)
    # Enforce stable order inside each group for torch versions without stable argsort.
    sort_key = group_inds.to(torch.int64) * (group_inds.shape[0] + 1) + orig_pos
    sorted_inds = torch.argsort(sort_key)
    sorted_groups = group_inds[sorted_inds]
    numel = sorted_groups.shape[0]

    is_new_group = torch.ones(numel, dtype=torch.bool, device=group_inds.device)
    is_new_group[1:] = sorted_groups[1:] != sorted_groups[:-1]
    group_ids = torch.cumsum(is_new_group.to(torch.int64), dim=0) - 1

    start_pos = torch.zeros(group_ids[-1].item() + 1, dtype=torch.int64, device=group_inds.device)
    new_group_pos = torch.nonzero(is_new_group, as_tuple=False).flatten().to(torch.int64)
    start_pos[group_ids[is_new_group]] = new_group_pos

    running = torch.arange(numel, device=group_inds.device, dtype=torch.int64) - start_pos[group_ids]
    running = running.to(group_inds.dtype)

    out_inds = torch.empty_like(group_inds)
    out_inds[sorted_inds] = running
    return out_inds


class IngroupIndicesFunction(Function):

    @staticmethod
    def forward(ctx, group_inds):

        if ingroup_inds_cuda is not None and group_inds.is_cuda:
            out_inds = torch.zeros_like(group_inds) - 1
            ingroup_inds_cuda.forward(group_inds, out_inds)
        else:
            out_inds = _ingroup_inds_fallback(group_inds)

        ctx.mark_non_differentiable(out_inds)

        return out_inds

    @staticmethod
    def backward(ctx, g):

        return None

ingroup_inds = IngroupIndicesFunction.apply
