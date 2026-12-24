"""Single local controller; directory locks also exclude other processes."""
import logging
import threading
import time

import config
from .ownership import Writer, WriterBusy
from .training_job import TrainingJob

logger = logging.getLogger(config.LOGGER_NAME)


class LaunchError(RuntimeError):
    pass


class TrainingJobManager:
    def __init__(self):
        self.mutex = threading.RLock()
        self.job = None
        self._launch_failure = None

    def start_training(self, dataset_name, model_config, batch_size, max_steps, lr=None,
                       warmup_steps=None, reset_optimizer=False, freeze_modules=None,
                       freeze_language_core=False):
        with self.mutex:
            if self.job is not None and not self.job.completed:
                raise WriterBusy('A local training job is already queued, running or stopping.')
            owner = None
            try:
                owner = Writer(config.CHECKPOINT_DIR)
                job = TrainingJob(self, owner, dataset_name=dataset_name, model_config=model_config,
                                  batch_size=batch_size, max_steps=max_steps, lr=lr,
                                  warmup_steps=warmup_steps, reset_optimizer=reset_optimizer,
                                  freeze_modules=freeze_modules, freeze_language_core=freeze_language_core)
                self.job = job
                self._launch_failure = None
                job.start()
            except Exception as exc:
                if owner is None and isinstance(exc, WriterBusy):
                    raise
                logger.exception('Training launch failed')
                self.job = None
                message = f'Training launch failed: {exc}. Check the checkpoint directory and retry.'
                self._launch_failure = dict(state='failed', running=False, completed=True, error=message,
                                            dataset=dataset_name, max_steps=max_steps,
                                            latest_metrics=None, elapsed=None)
                if owner is not None:
                    try:
                        owner.close()
                    except OSError as cleanup:
                        message += f' Reservation cleanup failed: {cleanup}'
                        self._launch_failure['error'] = message
                raise LaunchError(message) from exc

    def finish(self, job, outcome, error):
        with self.mutex:
            if self.job is not job or job.completed:
                return
            try:
                job.owner.close()
            except OSError as exc:
                outcome, error = 'failed', f'Checkpoint reservation cleanup failed: {exc}'
            job.end_time = time.monotonic()
            job.state, job.error = outcome, error

    def status(self):
        with self.mutex:
            if self.job is not None:
                return self.job.status()
            if self._launch_failure:
                return self._launch_failure.copy()
            return {'running': False, 'message': 'No training job started'}

    def latest_metrics(self):
        return self.status().get('latest_metrics')

    def stop(self):
        with self.mutex:
            if self.job is None or not self.job.running:
                return False
            self.job.state = 'stopping'
            self.job.stop_flag[0] = True
            return True
