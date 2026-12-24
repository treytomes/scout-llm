"""Local worker. State changes and snapshots share its manager's mutex."""
from contextlib import closing
import logging
import threading
import time

import config
from .train import run_training

logger = logging.getLogger(config.LOGGER_NAME)


class TrainingJob(threading.Thread):
    def __init__(self, manager, owner, **options):
        super().__init__(daemon=True)
        self.manager = manager
        self.owner = owner
        self.options = options
        self.state = 'queued'
        self.error = None
        self.latest_metrics = None
        self.metrics_history = []
        self.start_time = None
        self.end_time = None
        self.stop_flag = [False]

    @property
    def running(self):
        return self.state in ('running', 'stopping')

    @property
    def completed(self):
        return self.state in ('completed', 'cancelled', 'failed')

    def run(self):
        with self.manager.mutex:
            if self.manager.job is not self or self.state != 'queued':
                return
            self.state = 'running'
            self.start_time = time.monotonic()
        outcome, error = 'failed', 'Training worker interrupted'
        try:
            with closing(run_training(**self.options, stop_flag=self.stop_flag, _owner=self.owner)) as stream:
                while True:
                    try:
                        metrics = next(stream)
                    except StopIteration as done:
                        outcome = 'cancelled' if done.value else 'completed'
                        break
                    with self.manager.mutex:
                        self.latest_metrics = metrics
                        self.metrics_history.append(metrics)
            error = None
        except Exception as exc:
            logger.exception('Training job failed')
            outcome, error = 'failed', str(exc) or type(exc).__name__
        finally:
            self.manager.finish(self, outcome, error)

    def status(self):
        with self.manager.mutex:
            elapsed = (self.end_time or time.monotonic()) - self.start_time if self.start_time else None
            return dict(state=self.state, running=self.running, completed=self.completed, error=self.error,
                        dataset=self.options['dataset_name'], max_steps=self.options['max_steps'],
                        latest_metrics=self.latest_metrics, elapsed=elapsed)
