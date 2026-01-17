from tqdm import tqdm
import argparse
from copy import deepcopy
import torch
import torch.nn.functional as F
import torch.optim
import torch.utils.data
from torch.utils.data import DataLoader

from prototree.prototree import ProtoTree

from util.log import Log


# ===================== [SimCLR] NT-Xent loss =====================
def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """
    NT-Xent loss for SimCLR.
    z1, z2: (B, D) already L2-normalized
    """
    assert z1.shape == z2.shape
    B = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)  # (2B, D)

    # cosine similarity since normalized -> dot product
    logits = (z @ z.T) / tau  # (2B, 2B)

    # mask self-similarity
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    logits = logits.masked_fill(mask, float('-inf'))

    # positive pairs: i <-> i+B
    labels = torch.arange(2 * B, device=z.device)
    labels = (labels + B) % (2 * B)

    return F.cross_entropy(logits, labels)
# ================================================================


def train_epoch(tree: ProtoTree,
                train_loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                epoch: int,
                disable_derivative_free_leaf_optim: bool,
                device,
                log: Log = None,
                log_prefix: str = 'log_train_epochs',
                progress_prefix: str = 'Train Epoch'
                ) -> dict:

    tree = tree.to(device)
    # Make sure the model is in eval mode
    tree.eval()
    # Store info about the procedure
    train_info = dict()
    total_loss = 0.
    total_acc = 0.
    # Create a log if required
    log_loss = f'{log_prefix}_losses'

    nr_batches = float(len(train_loader))
    with torch.no_grad():
        _old_dist_params = dict()
        for leaf in tree.leaves:
            _old_dist_params[leaf] = leaf._dist_params.detach().clone()
        # Optimize class distributions in leafs
        eye = torch.eye(tree._num_classes).to(device)

    # Show progress on progress bar
    train_iter = tqdm(enumerate(train_loader),
                    total=len(train_loader),
                    desc=progress_prefix+' %s'%epoch,
                    ncols=0)
    # Iterate through the data set to update leaves, prototypes and network
    for i, (xs, ys) in train_iter:
        # Make sure the model is in train mode
        tree.train()
        # Reset the gradients
        optimizer.zero_grad()

        # ===================== [SimCLR] unpack =====================
        # xs can be:
        # 1) Tensor: (B,C,H,W)
        # 2) Tuple/List: (x1, x2)  (two augmented views)
        if isinstance(xs, (tuple, list)) and len(xs) == 2:
            x1, x2 = xs
            x1 = x1.to(device)
            x2 = x2.to(device)
        else:
            x1 = xs.to(device)
            x2 = None
        ys = ys.to(device)
        # ===========================================================

        # Perform a forward pass through the network (classification uses x1)
        ys_pred, info = tree.forward(x1)

        # Compute the classification loss
        if tree._log_probabilities:
            loss = F.nll_loss(ys_pred, ys)
        else:
            loss = F.nll_loss(torch.log(ys_pred), ys)

        # ===================== [SimCLR] contrast loss =====================
        if (x2 is not None) and getattr(tree, '_use_simclr', False):
            z1 = tree.simclr_embed(x1)
            z2 = tree.simclr_embed(x2)
            loss_con = nt_xent_loss(z1, z2, tau=getattr(tree, '_simclr_tau', 0.5))
            loss = loss + getattr(tree, '_simclr_weight', 0.5) * loss_con
        # ================================================================

        # Compute the gradient
        loss.backward()
        # Update model parameters
        optimizer.step()

        if not disable_derivative_free_leaf_optim:
            # Update leaves with derivate-free algorithm
            # Make sure the tree is in eval mode
            tree.eval()
            with torch.no_grad():
                target = eye[ys]  # shape (batchsize, num_classes)
                for leaf in tree.leaves:
                    if tree._log_probabilities:
                        # log version
                        update = torch.exp(torch.logsumexp(info['pa_tensor'][leaf.index] + leaf.distribution() + torch.log(target) - ys_pred, dim=0))
                    else:
                        update = torch.sum((info['pa_tensor'][leaf.index] * leaf.distribution() * target) / ys_pred, dim=0)
                    leaf._dist_params -= (_old_dist_params[leaf] / nr_batches)
                    F.relu_(leaf._dist_params)  # dist_params can get slightly negative due to floating point issues
                    leaf._dist_params += update

        # Count the number of correct classifications
        ys_pred_max = torch.argmax(ys_pred, dim=1)

        correct = torch.sum(torch.eq(ys_pred_max, ys))
        acc = correct.item() / float(x1.size(0))  # <-- [SimCLR] fix

        train_iter.set_postfix_str(
            f'Batch [{i + 1}/{len(train_loader)}], Loss: {loss.item():.3f}, Acc: {acc:.3f}'
        )
        # Compute metrics over this batch
        total_loss += loss.item()
        total_acc += acc

        if log is not None:
            log.log_values(log_loss, epoch, i + 1, loss.item(), acc)

    train_info['loss'] = total_loss / float(i + 1)
    train_info['train_accuracy'] = total_acc / float(i + 1)
    return train_info


def train_epoch_kontschieder(tree: ProtoTree,
                train_loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                epoch: int,
                disable_derivative_free_leaf_optim: bool,
                device,
                log: Log = None,
                log_prefix: str = 'log_train_epochs',
                progress_prefix: str = 'Train Epoch'
                ) -> dict:

    tree = tree.to(device)

    # Store info about the procedure
    train_info = dict()
    total_loss = 0.
    total_acc = 0.

    # Create a log if required
    log_loss = f'{log_prefix}_losses'
    if log is not None and epoch == 1:
        log.create_log(log_loss, 'epoch', 'batch', 'loss', 'batch_train_acc')

    # Reset the gradients
    optimizer.zero_grad()

    if disable_derivative_free_leaf_optim:
        print("WARNING: kontschieder arguments will be ignored when training leaves with gradient descent")
    else:
        if tree._kontschieder_normalization:
            # Iterate over the dataset multiple times to learn leaves following Kontschieder's approach
            for _ in range(10):
                # Train leaves with derivative-free algorithm using normalization factor
                train_leaves_epoch(tree, train_loader, epoch, device)
        else:
            # Train leaves with Kontschieder's derivative-free algorithm, but using softmax
            train_leaves_epoch(tree, train_loader, epoch, device)

    # Train prototypes and network.
    train_iter = tqdm(enumerate(train_loader),
                        total=len(train_loader),
                        desc=progress_prefix+' %s'%epoch,
                        ncols=0)
    # Make sure the model is in train mode
    tree.train()
    for i, (xs, ys) in train_iter:

        # ===================== [SimCLR] unpack =====================
        if isinstance(xs, (tuple, list)) and len(xs) == 2:
            x1, x2 = xs
            x1 = x1.to(device)
            x2 = x2.to(device)
        else:
            x1 = xs.to(device)
            x2 = None
        ys = ys.to(device)
        # ===========================================================

        # Reset the gradients
        optimizer.zero_grad()
        # Perform a forward pass through the network (classification uses x1)
        ys_pred, _ = tree.forward(x1)

        # Compute the classification loss
        if tree._log_probabilities:
            loss = F.nll_loss(ys_pred, ys)
        else:
            loss = F.nll_loss(torch.log(ys_pred), ys)

        # ===================== [SimCLR] contrast loss =====================
        if (x2 is not None) and getattr(tree, '_use_simclr', False):
            z1 = tree.simclr_embed(x1)
            z2 = tree.simclr_embed(x2)
            loss_con = nt_xent_loss(z1, z2, tau=getattr(tree, '_simclr_tau', 0.5))
            loss = loss + getattr(tree, '_simclr_weight', 0.1) * loss_con
        # ================================================================

        # Compute the gradient
        loss.backward()
        # Update model parameters
        optimizer.step()

        # Count the number of correct classifications
        ys_pred = torch.argmax(ys_pred, dim=1)

        correct = torch.sum(torch.eq(ys_pred, ys))
        acc = correct.item() / float(x1.size(0))  # <-- [SimCLR] fix

        train_iter.set_postfix_str(
            f'Batch [{i + 1}/{len(train_loader)}], Loss: {loss.item():.3f}, Acc: {acc:.3f}'
        )
        # Compute metrics over this batch
        total_loss += loss.item()
        total_acc += acc

        if log is not None:
            log.log_values(log_loss, epoch, i + 1, loss.item(), acc)

    train_info['loss'] = total_loss / float(i + 1)
    train_info['train_accuracy'] = total_acc / float(i + 1)
    return train_info


# Updates leaves with derivative-free algorithm
def train_leaves_epoch(tree: ProtoTree,
                        train_loader: DataLoader,
                        epoch: int,
                        device,
                        progress_prefix: str = 'Train Leafs Epoch'
                        ) -> dict:

    # Make sure the tree is in eval mode for updating leafs
    tree.eval()

    with torch.no_grad():
        _old_dist_params = dict()
        for leaf in tree.leaves:
            _old_dist_params[leaf] = leaf._dist_params.detach().clone()
        # Optimize class distributions in leafs
        eye = torch.eye(tree._num_classes).to(device)

        # Show progress on progress bar
        train_iter = tqdm(enumerate(train_loader),
                        total=len(train_loader),
                        desc=progress_prefix+' %s'%epoch,
                        ncols=0)

        # Iterate through the data set
        update_sum = dict()

        # Create empty tensor for each leaf that will be filled with new values
        for leaf in tree.leaves:
            update_sum[leaf] = torch.zeros_like(leaf._dist_params)

        for i, (xs, ys) in train_iter:
            # ===================== [SimCLR] unpack =====================
            # leaf update should use a single view (use x1 if tuple)
            if isinstance(xs, (tuple, list)) and len(xs) == 2:
                x1, _x2 = xs
                xs_in = x1.to(device)
            else:
                xs_in = xs.to(device)
            ys = ys.to(device)
            # ===========================================================

            # Train leafs without gradient descent
            out, info = tree.forward(xs_in)
            target = eye[ys]  # shape (batchsize, num_classes)
            for leaf in tree.leaves:
                if tree._log_probabilities:
                    # log version
                    update = torch.exp(torch.logsumexp(info['pa_tensor'][leaf.index] + leaf.distribution() + torch.log(target) - out, dim=0))
                else:
                    update = torch.sum((info['pa_tensor'][leaf.index] * leaf.distribution() * target) / out, dim=0)
                update_sum[leaf] += update

        for leaf in tree.leaves:
            leaf._dist_params -= leaf._dist_params  # set current dist params to zero
            leaf._dist_params += update_sum[leaf]   # give dist params new value
