"""
train/dream_cycle.py

Dream cycle: trains Scout on a single conversation, then locks it permanently.

Two passes:
  1. SFT (supervised fine-tune) on the full post-edit conversation transcript.
  2. DPO on any assistant messages that have edit history (edits[-1] = rejected,
     current content = chosen).

After training completes, sets conversation status → locked.
"""

import logging
import threading
import time
from typing import Optional

import config
from chat import conversation_store as store
from .development import Development

logger = logging.getLogger(config.LOGGER_NAME)


# ─────────────────────────────────────────────────────────────
# Helpers — conversation → training data
# ─────────────────────────────────────────────────────────────

def _build_sft_text(messages: list[dict]) -> str:
    """Format conversation as the same [Speaker] prompt the model was trained on."""
    parts = []
    for msg in messages:
        speaker = msg.get("user_name", "Trey") if msg["role"] == "user" else "Scout"
        parts.append(f"[{speaker}] {msg['content']}")
    return "\n\n".join(parts)


def _extract_dpo_pairs(messages: list[dict]) -> list[dict]:
    """
    Return list of {prompt, chosen, rejected} dicts.

    prompt  — conversation up to (but not including) the assistant turn
    chosen  — current content of the assistant message
    rejected — the content before the most recent edit (edits[-1])
    """
    pairs = []
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        edits = msg.get("edits", [])
        if not edits:
            continue
        prompt_parts = []
        for prev in messages[:i]:
            speaker = prev.get("user_name", "Trey") if prev["role"] == "user" else "Scout"
            prompt_parts.append(f"[{speaker}] {prev['content']}")
        prompt_parts.append("[Scout]")
        pairs.append({
            "prompt": "\n\n".join(prompt_parts),
            "chosen": msg["content"],
            "rejected": edits[-1]["content"],
        })
    return pairs


# ─────────────────────────────────────────────────────────────
# Inline dataset
# ─────────────────────────────────────────────────────────────

import torch
from torch.utils.data import Dataset


class _SFTDataset(Dataset):
    def __init__(self, text: str, tokenizer, block_size: int):
        ids = tokenizer.encode(text)
        # Build overlapping blocks so a short conversation still produces samples
        self.blocks = []
        stride = max(1, block_size // 2)
        for start in range(0, max(1, len(ids) - block_size + 1), stride):
            chunk = ids[start:start + block_size]
            if len(chunk) < 16:
                continue
            if len(chunk) < block_size:
                chunk = chunk + [tokenizer.eos_token_id] * (block_size - len(chunk))
            self.blocks.append(chunk)
        if not self.blocks:
            # Conversation shorter than block_size — use the whole thing once
            padded = ids + [tokenizer.eos_token_id] * max(0, block_size - len(ids))
            self.blocks.append(padded[:block_size])

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        ids = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {"input_ids": ids[:-1], "labels": ids[1:]}


class _DPODataset(Dataset):
    def __init__(self, pairs: list[dict], tokenizer, block_size: int):
        self.samples = []
        for p in pairs:
            def _enc(text):
                ids = tokenizer.encode(text)
                if len(ids) < block_size:
                    ids = ids + [tokenizer.eos_token_id] * (block_size - len(ids))
                return ids[:block_size]
            self.samples.append({
                "prompt_ids":   torch.tensor(_enc(p["prompt"]),   dtype=torch.long),
                "chosen_ids":   torch.tensor(_enc(p["prompt"] + " " + p["chosen"]), dtype=torch.long),
                "rejected_ids": torch.tensor(_enc(p["prompt"] + " " + p["rejected"]), dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ─────────────────────────────────────────────────────────────
# DPO loss
# ─────────────────────────────────────────────────────────────

import torch.nn.functional as F


def _log_probs(model, ids: torch.Tensor) -> torch.Tensor:
    """Sum of log-probs for the token sequence under the model."""
    x, y = ids[:, :-1], ids[:, 1:]
    with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
        logits = model(x)
    lp = F.log_softmax(logits, dim=-1)
    return lp.gather(2, y.unsqueeze(-1)).squeeze(-1).sum(dim=-1)


def _dpo_loss(model, chosen_ids, rejected_ids, beta=0.1):
    lp_chosen   = _log_probs(model, chosen_ids)
    lp_rejected = _log_probs(model, rejected_ids)
    return -F.logsigmoid(beta * (lp_chosen - lp_rejected)).mean()


# ─────────────────────────────────────────────────────────────
# Dream cycle job
# ─────────────────────────────────────────────────────────────

class ConversationChanged(RuntimeError):
    """The selected conversation changed while loading its model."""


class DreamCycleJob(threading.Thread):
    """
    Runs SFT + optional DPO on a single conversation, then locks it.

    Steps are derived from dataset size × epoch targets so training
    intensity is consistent regardless of conversation length.

    LR rationale:
      sft_lr=1e-5  — below the min_lr used in main training (3e-5); safe for
                     a small nudge without disturbing the base weights.
      dpo_lr=1e-7  — matches v1 DPO conservatism; with only a handful of pairs
                     the gradient is perfectly correlated, so lr matters more.
      beta=0.05    — v1 recommendation; lower beta = softer preference push.
    """

    def __init__(
        self,
        conversation_id: str,
        sft_epochs: int = 8,
        dpo_epochs: int = 3,
        sft_lr: float = 1e-5,
        dpo_lr: float = 1e-7,
        beta: float = 0.05,
        *, source="latest.pt",
    ):
        super().__init__(daemon=True)
        self.conversation_id = conversation_id
        self.operation = Development(source)
        self.prior_status = None
        self.sft_epochs = sft_epochs
        self.dpo_epochs = dpo_epochs
        self.sft_lr = sft_lr
        self.dpo_lr = dpo_lr
        self.beta = beta

        self.running = False
        self.completed = False
        self.error: Optional[str] = None
        self.phase = "pending"   # pending → sft → dpo → locking → done
        self.progress = 0        # 0–100
        self.sft_steps = 0       # computed at runtime from dataset size
        self.dpo_steps = 0
        self.start_time: Optional[float] = None

    def _set_status(self, status):
        result = store.set_conversation_status(self.conversation_id, status)
        if not result or result.get('id') != self.conversation_id or result.get('status') != status:
            raise RuntimeError(f'Conversation did not enter {status} state')

    def admit(self, previous):
        self.operation.__enter__()
        current = store.get_conversation(self.conversation_id)
        if (not current or current.get('id') != self.conversation_id
                or current.get('status', 'active') != previous):
            raise ConversationChanged('Conversation changed; refresh before starting a dream')
        self.prior_status = previous
        self._set_status('training')

    def cleanup(self, error=None):
        problems = [error] if error else []
        try:
            if self.prior_status and not self.operation.outcome:
                current = store.get_conversation(self.conversation_id)
                if not current or current.get('id') != self.conversation_id:
                    raise RuntimeError('Conversation missing or changed')
                if current.get('status') == 'training':
                    self._set_status(self.prior_status)
                elif current.get('status', 'active') != self.prior_status:
                    raise RuntimeError('Conversation state changed; not rolling back')
        except Exception as exc:
            problems.append(f'Rollback failed: {exc}')
        finally:
            try:
                self.operation.close()
            except Exception as exc:
                problems.append(f'Cleanup failed: {exc}')
        self.error = '; '.join(problems) or None
        if self.error:
            self.phase = 'failed'
        self.running = False
        self.completed = True

    def run(self):
        from torch.optim import AdamW
        from torch.utils.data import DataLoader

        self.running = True
        self.start_time = time.time()
        try:
            conv = store.get_conversation(self.conversation_id)
            if not conv or conv.get('id') != self.conversation_id or conv.get('status') != 'training':
                raise RuntimeError('Expected the admitted training conversation')
            messages = conv.get('messages', [])
            if not messages:
                raise RuntimeError('Conversation has no messages.')
            sft_text = _build_sft_text(messages)
            dpo_pairs = _extract_dpo_pairs(messages)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            tokenizer = self.operation.tokenizer
            model = self.operation.begin(device)
            block_size = model.max_seq
            self.use_lora = use_lora = self.operation.kind != 'direct'

            # ── Build datasets and derive step counts ──────────────────────────
            sft_ds = _SFTDataset(sft_text, tokenizer, block_size)
            self.sft_steps = len(sft_ds) * self.sft_epochs

            dpo_ds = _DPODataset(dpo_pairs, tokenizer, block_size) if dpo_pairs else None
            self.dpo_steps = len(dpo_ds) * self.dpo_epochs if dpo_ds else 0

            total_steps = self.sft_steps + self.dpo_steps
            mode_label = "LoRA" if use_lora else "direct"
            logger.info(
                "Dream cycle [%s]: %d SFT blocks × %d epochs = %d steps; "
                "%d DPO pairs × %d epochs = %d steps",
                mode_label,
                len(sft_ds), self.sft_epochs, self.sft_steps,
                len(dpo_pairs), self.dpo_epochs, self.dpo_steps,
            )

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if not trainable_params:
                raise RuntimeError("No trainable parameters found for dream cycle.")

            n_trainable = sum(p.numel() for p in trainable_params)
            logger.info("Dream cycle: %d trainable params (%.1fK)", n_trainable, n_trainable / 1000)

            # ── SFT pass ───────────────────────────────────────────────────────
            self.phase = "sft"

            sft_loader = DataLoader(sft_ds, batch_size=1, shuffle=True)
            sft_iter = iter(sft_loader)

            optimizer = AdamW(trainable_params, lr=self.sft_lr)
            sft_first_loss = None
            sft_last_loss = None

            for step in range(self.sft_steps):
                try:
                    batch = next(sft_iter)
                except StopIteration:
                    sft_iter = iter(sft_loader)
                    batch = next(sft_iter)

                x = batch["input_ids"].to(device)
                y = batch["labels"].to(device)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

                loss_val = loss.item()
                if sft_first_loss is None:
                    sft_first_loss = loss_val
                sft_last_loss = loss_val

                self.progress = int((step + 1) / max(total_steps, 1) * 100)
                logger.debug("Dream SFT step %d/%d loss %.4f", step + 1, self.sft_steps, loss_val)

            logger.info("Dream SFT complete: loss %.4f → %.4f over %d steps",
                        sft_first_loss, sft_last_loss, self.sft_steps)

            # ── DPO pass ───────────────────────────────────────────────────────
            if dpo_ds and self.dpo_steps > 0:
                self.phase = "dpo"
                logger.info("Dream cycle DPO: %d pairs × %d epochs = %d steps",
                            len(dpo_pairs), self.dpo_epochs, self.dpo_steps)

                dpo_loader = DataLoader(dpo_ds, batch_size=1, shuffle=True)
                dpo_iter = iter(dpo_loader)

                dpo_optimizer = AdamW(trainable_params, lr=self.dpo_lr)
                dpo_first_loss = None
                dpo_last_loss = None

                for step in range(self.dpo_steps):
                    try:
                        batch = next(dpo_iter)
                    except StopIteration:
                        dpo_iter = iter(dpo_loader)
                        batch = next(dpo_iter)

                    chosen   = batch["chosen_ids"].to(device)
                    rejected = batch["rejected_ids"].to(device)

                    loss = _dpo_loss(model, chosen, rejected, beta=self.beta)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    dpo_optimizer.step()
                    dpo_optimizer.zero_grad()

                    loss_val = loss.item()
                    if dpo_first_loss is None:
                        dpo_first_loss = loss_val
                    dpo_last_loss = loss_val

                    self.progress = int(
                        (self.sft_steps + step + 1) / max(total_steps, 1) * 100
                    )
                    logger.debug("Dream DPO step %d/%d loss %.4f", step + 1, self.dpo_steps, loss_val)

                logger.info("Dream DPO complete: loss %.4f → %.4f over %d steps",
                            dpo_first_loss, dpo_last_loss, self.dpo_steps)
            else:
                logger.info("Dream cycle: no DPO pairs, skipping DPO pass.")

            self.phase = 'locking'
            self.operation.finish(len(tokenizer.encode(sft_text)))
            self._set_status('locked')
            self.phase = 'done'
            self.progress = 100
        except Exception as exc:
            logger.exception('Dream cycle failed')
            self.error = str(exc) or type(exc).__name__
        finally:
            self.cleanup(self.error)

    def status(self) -> dict:
        return {
            "source": self.operation.source,
            "outcome": self.operation.outcome,
            "generation": self.operation.generation,
            "contribution_id": self.operation.contribution_id,
            "running": self.running,
            "completed": self.completed,
            "error": self.error,
            "phase": self.phase,
            "progress": self.progress,
            "sft_steps": self.sft_steps,
            "dpo_steps": self.dpo_steps,
            "use_lora": getattr(self, "use_lora", None),
            "elapsed": time.time() - self.start_time if self.start_time else None,
        }
