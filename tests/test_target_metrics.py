"""Synthetic valid-target accounting checks for #22 AC-3."""

import gc
import weakref

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from train.target_metrics import TargetMetrics, target_loss, validation_loss


CPU = torch.device('cpu')


def batches():
    # Fixed logits keep the visible contexts identical in the unpadded control.
    return [
        {'input_ids': torch.tensor([[[3., 0.], [0., 3.]], [[2., 0.], [4., 0.]]]),
         'labels': torch.tensor([[0, 1], [0, -100]])},
        {'input_ids': torch.tensor([[[0., 3.], [1., 2.]]]),
         'labels': torch.tensor([[0, -100]])},
    ]


def control():
    return F.cross_entropy(torch.tensor([[3., 0.], [0., 3.], [2., 0.], [0., 3.]]),
                           torch.tensor([0, 1, 0, 0]), reduction='none')


def test_validation_weights_uneven_batches_by_targets():
    model = nn.Identity()
    assert validation_loss(model, batches(), CPU, 1) == pytest.approx(control()[:3].mean().item())
    assert validation_loss(model, batches(), CPU) == pytest.approx(control().mean().item())


def test_loss_and_gradients_match_only_visible_targets():
    batch = batches()[0]
    labels = batch['labels']
    # Include both a masked carry position and right padding.
    labels = F.pad(labels, (1, 0), value=-100)
    logits = F.pad(batch['input_ids'], (0, 0, 1, 0)).requires_grad_()
    loss, count = target_loss(logits, labels)
    assert type(count) is int and count == 3
    assert loss.ndim == 0
    assert loss.item() * count == pytest.approx(control()[:3].sum().item())
    grad, = torch.autograd.grad(loss, logits)
    visible = labels != -100
    compact = logits.detach()[visible].requires_grad_()
    reference = F.cross_entropy(compact, torch.tensor([0, 1, 0]))
    expected, = torch.autograd.grad(reference, compact)
    torch.testing.assert_close(grad[visible], expected)
    assert not grad[~visible].any()

    changed = logits.detach().clone()
    changed[~visible] = torch.tensor([-100., 100.])
    masked_loss, _ = target_loss(changed.requires_grad_(), labels)
    torch.testing.assert_close(masked_loss, loss)
    torch.testing.assert_close(torch.autograd.grad(masked_loss, changed)[0], grad)
    changed = changed.detach()
    changed[0, 1, 0] -= 5  # A real token ID zero is trainable.
    new_loss, _ = target_loss(changed.requires_grad_(), labels)
    assert new_loss.item() > loss.item() + 0.5
    assert not torch.allclose(torch.autograd.grad(new_loss, changed)[0], grad)


def test_invocation_average_and_interval_throughput():
    metrics = TargetMetrics(start_time=10.)
    assert metrics.average is None
    for batch in batches():
        loss, n = target_loss(batch['input_ids'], batch['labels'])
        metrics.add(loss.item(), n)
    assert metrics.rate(12.) == 2.
    assert metrics.average == pytest.approx(control().mean().item())
    metrics.add(2., 3)
    assert metrics.rate(12.5) == 6.
    assert metrics.rate(13.) == 0.
    assert metrics.average == pytest.approx((control().sum().item() + 6.) / 7)


@pytest.mark.parametrize('loader', [None, [], [{'input_ids': torch.zeros(1, 1, 2),
                                               'labels': torch.tensor([[-100]])}]])
def test_no_validation_value(loader):
    assert validation_loss(nn.Identity(), loader, CPU) is None


def test_default_cap_does_not_fetch_an_extra_batch():
    def limited():
        for _ in range(20):
            yield batches()[1]
        pytest.fail('read beyond validation cap')

    assert validation_loss(nn.Identity(), limited(), CPU) == pytest.approx(control()[-1].item())


@pytest.mark.parametrize('fail', [False, True])
def test_validation_is_inference_only_and_restores_mixed_modes(fail):
    class Probe(nn.Module):
        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            assert torch.is_autocast_enabled('cpu')
            if fail:
                raise RuntimeError('synthetic failure')
            return x

    model = nn.Sequential(nn.Dropout().eval(), Probe())
    if fail:
        with pytest.raises(RuntimeError, match='synthetic failure'):
            validation_loss(model, batches(), CPU)
    else:
        assert validation_loss(model, batches(), CPU) == pytest.approx(control().mean().item())
    assert [m.training for m in model.modules()] == [True, False, True]


def test_validation_does_not_retain_batch_tensors():
    refs = []

    def stream():
        for batch in batches():
            refs.extend(weakref.ref(tensor) for tensor in batch.values())
            yield batch

    assert validation_loss(nn.Identity(), stream(), CPU) == pytest.approx(control().mean().item())
    gc.collect()
    assert len(refs) == 4 and all(ref() is None for ref in refs)
