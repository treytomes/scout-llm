"""Loss and throughput measured in scored next-token targets."""

from itertools import islice

import torch
from torch.nn import functional as F


def target_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return differentiable mean and count; an entirely masked batch scores zero."""
    count = (labels != -100).sum().item()
    total = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                            ignore_index=-100, reduction='sum')
    return total / max(count, 1), count


class TargetMetrics:
    """Accumulate detached scalar totals without retaining batches or graphs."""

    def __init__(self, start_time: float):
        self._start = start_time
        self._interval_count = 0
        self._total_count = 0
        self._total_loss = 0.0

    def add(self, batch_loss_float: float, valid_count: int) -> None:
        self._total_loss += batch_loss_float * valid_count
        self._total_count += valid_count
        self._interval_count += valid_count

    @property
    def average(self) -> float | None:
        return self._total_loss / self._total_count if self._total_count else None

    def rate(self, now: float) -> float:
        elapsed = now - self._start
        rate = self._interval_count / elapsed if elapsed > 0 else 0.0
        self._start = now
        self._interval_count = 0
        return rate


@torch.no_grad()
def validation_loss(model, loader, device, num_batches: int = 20) -> float | None:
    """Weight only scored targets from the first num_batches of validation."""
    if loader is None:
        return None

    metrics = TargetMetrics(start_time=0.0)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for batch in islice(loader, num_batches):
            x = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss, count = target_loss(model(x), labels)
            metrics.add(loss.item(), count)
    finally:
        # Recursive train() would re-enable dropout in frozen modules.
        for module, training in modes:
            module.training = training
    return metrics.average
