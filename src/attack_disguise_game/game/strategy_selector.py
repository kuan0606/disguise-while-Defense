"""Stage 2: RoBERTa Strategy Selector with SFT Pre-training & Policy Gradient (Eq. 4).

References:
- Sec. III-E: Transforms PG for prompt generation into PG for text classification
  selecting strategies from A_{s,d} (6 strategies) and A_{s,a} (10 strategies).
- Eq. 4: REINFORCE policy gradient update maximizing accumulated return R_i.
  Note: The paper prints `theta <- theta - alpha * grad(log pi) * R_i`, whereas
  maximizing expected return in REINFORCE corresponds to gradient ascent
  `theta <- theta + alpha * grad(log pi) * R_i` (minimizing PyTorch loss
  `-log pi * R_i`). We implement reward-maximizing gradient ascent so positive
  rewards increase the probability of selected strategies.
- Appendix B: `roberta-base`, SFT 10 epochs, batch size 2, AdamW lr=1e-5,
  weight_decay=0.01, 70%/15%/15% train/val/test split, pseudo-labels via LLM ICL.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
)

from attack_disguise_game.config import StrategySelectorConfig
from attack_disguise_game.llm.base import LLMBackend
from attack_disguise_game.prompts import PromptStrategy, build_pseudo_label_prompt


class SimpleHashTokenizer:
    """Zero-download deterministic tokenizer used only with `roberta-tiny-local`."""

    def __init__(self, vocab_size: int = 2048, pad_token_id: int = 1) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.bos_token_id = 0
        self.eos_token_id = 2

    def _encode_single(self, text: str, max_length: int) -> list[int]:
        tokens = text.lower().split()
        ids = [self.bos_token_id]
        for tok in tokens[: max(1, max_length - 2)]:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            ids.append(3 + (h % (self.vocab_size - 3)))
        ids.append(self.eos_token_id)
        return ids

    def __call__(
        self,
        texts: str | Sequence[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        if isinstance(texts, str):
            batch = [texts]
        else:
            batch = list(texts)
        encoded = [
            self._encode_single(t, max_length if truncation else 1024) for t in batch
        ]
        max_len = max(len(seq) for seq in encoded) if padding else len(encoded[0])
        input_ids = []
        attention_mask = []
        for seq in encoded:
            pad_n = max_len - len(seq)
            input_ids.append(seq + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(seq) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    def save_pretrained(self, save_dir: str | Path) -> None:
        target = Path(save_dir)
        target.mkdir(parents=True, exist_ok=True)
        with (target / "simple_hash_tokenizer.json").open("w", encoding="utf-8") as f:
            json.dump(
                {"vocab_size": self.vocab_size, "pad_token_id": self.pad_token_id}, f
            )

    @classmethod
    def from_pretrained(cls, load_dir: str | Path) -> "SimpleHashTokenizer":
        with (Path(load_dir) / "simple_hash_tokenizer.json").open(
            "r", encoding="utf-8"
        ) as f:
            data = json.load(f)
        return cls(**data)


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def compute_returns_to_go(rewards: Sequence[float], gamma: float = 1.0) -> list[float]:
    """Compute accumulated return-to-go R_i = sum_{t=i}^{L} gamma^{t-i} r_t (Sec. III-E)."""
    returns = [0.0] * len(rewards)
    running = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running = float(rewards[idx]) + gamma * running
        returns[idx] = running
    return returns


class StrategySelector:
    """RoBERTa text-classification policy network selecting prompt strategies A_s."""

    def __init__(
        self,
        num_strategies: int,
        config: StrategySelectorConfig | None = None,
        role: str = "disguiser",
        seed: int = 42,
    ) -> None:
        self.num_strategies = num_strategies
        self.config = config or StrategySelectorConfig()
        self.role = role
        self.device = _resolve_device(self.config.device)

        torch.manual_seed(seed)
        self._is_tiny_local = self.config.model_name_or_path == "roberta-tiny-local"
        self.tokenizer: Any
        self.model: nn.Module

        if self._is_tiny_local:
            self.tokenizer = SimpleHashTokenizer(vocab_size=2048, pad_token_id=1)
            roberta_cfg = RobertaConfig(
                vocab_size=2048,
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=128,
                max_position_embeddings=self.config.max_length + 4,
                pad_token_id=1,
                num_labels=num_strategies,
            )
            self.model = RobertaForSequenceClassification(roberta_cfg)
        else:
            load_path = Path(self.config.model_name_or_path)
            if load_path.exists() and (load_path / "simple_hash_tokenizer.json").exists():
                self._is_tiny_local = True
                self.tokenizer = SimpleHashTokenizer.from_pretrained(load_path)
                self.model = RobertaForSequenceClassification.from_pretrained(
                    str(load_path),
                    num_labels=num_strategies,
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.config.model_name_or_path
                )
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.config.model_name_or_path,
                    num_labels=num_strategies,
                    ignore_mismatched_sizes=True,
                )

        self.model.to(self.device)
        self.pg_optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.pg_lr,
            weight_decay=self.config.pg_weight_decay,
        )

    def _tokenize(self, texts: str | Sequence[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def forward_logits(self, texts: str | Sequence[str]) -> torch.Tensor:
        """Compute classification logits of shape (batch, num_strategies)."""
        batch = self._tokenize(texts)
        outputs = self.model(**batch)
        return outputs.logits

    @torch.no_grad()
    def predict_probs(self, text: str) -> list[float]:
        """Return strategy probability distribution pi_theta(. | sample)."""
        self.model.eval()
        logits = self.forward_logits(text)[0]
        probs = F.softmax(logits, dim=-1)
        return [float(p) for p in probs.cpu().tolist()]

    @torch.no_grad()
    def select_action(
        self,
        text: str,
        greedy: bool = False,
    ) -> tuple[int, float, list[float]]:
        """Sample or greedily pick strategy index a_{s,i} from pi_theta(. | sample)."""
        self.model.eval()
        logits = self.forward_logits(text)[0]
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs=probs)
        if greedy:
            action = int(torch.argmax(probs).item())
            log_prob = float(dist.log_prob(torch.tensor(action, device=self.device)).item())
        else:
            sampled = dist.sample()
            action = int(sampled.item())
            log_prob = float(dist.log_prob(sampled).item())
        return action, log_prob, [float(p) for p in probs.cpu().tolist()]

    def policy_gradient_step(
        self,
        samples: Sequence[str],
        action_indices: Sequence[int],
        step_rewards: Sequence[float],
    ) -> float:
        """Execute one REINFORCE policy gradient update (Eq. 4, Algorithm 1 line 20).

        Maximizes E[sum_t log pi_theta(a_{s,t} | sample_t) * R_t] via minimizing
        L(theta) = -mean_t [ log pi_theta(a_{s,t} | sample_t) * R_t ].
        """
        if not samples:
            return 0.0
        if not (len(samples) == len(action_indices) == len(step_rewards)):
            raise ValueError("samples, action_indices, and step_rewards must match in length.")

        returns = compute_returns_to_go(step_rewards, gamma=self.config.pg_gamma)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
        if self.config.pg_use_baseline and len(returns) > 1:
            returns_t = returns_t - returns_t.mean()

        self.model.train()
        self.pg_optimizer.zero_grad()

        logits = self.forward_logits(list(samples))
        log_probs_all = F.log_softmax(logits, dim=-1)
        actions_t = torch.tensor(action_indices, dtype=torch.long, device=self.device)
        selected_log_probs = log_probs_all.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Negative sign converts gradient ascent on reward into standard gradient descent loss
        loss = -(selected_log_probs * returns_t).mean()
        loss.backward()
        if self.config.pg_max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.pg_max_grad_norm
            )
        self.pg_optimizer.step()
        return float(loss.item())

    def sft_train(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        seed: int = 42,
    ) -> dict[str, float]:
        """Supervised Fine-Tuning pre-training of strategy selector (Appendix B).

        Splits dataset 70%/15%/15%, optimizes cross-entropy with AdamW
        (lr=1e-5, weight_decay=0.01, batch_size=2, 10 epochs by default).
        """
        if len(texts) != len(labels) or len(texts) == 0:
            raise ValueError("SFT dataset must have non-empty matching texts and labels.")

        indices = list(range(len(texts)))
        random.Random(seed).shuffle(indices)
        n = len(indices)

        if n >= 6:
            n_train = max(2, int(round(n * self.config.sft_train_ratio)))
            n_val = max(1, int(round(n * self.config.sft_val_ratio)))
            if n_train + n_val >= n:
                n_val = max(1, n - n_train - 1)
            train_idx = indices[:n_train]
            val_idx = indices[n_train : n_train + n_val]
            test_idx = indices[n_train + n_val :] or val_idx
        else:
            train_idx = indices
            val_idx = indices
            test_idx = indices

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.sft_lr,
            weight_decay=self.config.sft_weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        bs = max(1, self.config.sft_batch_size)

        best_val_loss = math.inf
        best_state: dict[str, torch.Tensor] | None = None
        last_train_loss = 0.0

        for _epoch in range(self.config.sft_epochs):
            self.model.train()
            random.Random(seed + _epoch).shuffle(train_idx)
            epoch_loss = 0.0
            steps = 0
            for start in range(0, len(train_idx), bs):
                batch_ids = train_idx[start : start + bs]
                batch_texts = [texts[i] for i in batch_ids]
                batch_labels = torch.tensor(
                    [int(labels[i]) for i in batch_ids],
                    dtype=torch.long,
                    device=self.device,
                )
                optimizer.zero_grad()
                logits = self.forward_logits(batch_texts)
                loss = criterion(logits, batch_labels)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                steps += 1
            last_train_loss = epoch_loss / max(1, steps)

            val_loss, _ = self._eval_split(texts, labels, val_idx, criterion, bs)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }

        if best_state is not None:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()}
            )
        val_loss, val_acc = self._eval_split(texts, labels, val_idx, criterion, bs)
        test_loss, test_acc = self._eval_split(texts, labels, test_idx, criterion, bs)

        # Re-bind PG optimizer to updated weights
        self.pg_optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.pg_lr,
            weight_decay=self.config.pg_weight_decay,
        )
        return {
            "train_loss": last_train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "n_train": float(len(train_idx)),
            "n_val": float(len(val_idx)),
            "n_test": float(len(test_idx)),
        }

    @torch.no_grad()
    def _eval_split(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        split_idx: Sequence[int],
        criterion: nn.Module,
        batch_size: int,
    ) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for start in range(0, len(split_idx), batch_size):
            batch_ids = split_idx[start : start + batch_size]
            batch_texts = [texts[i] for i in batch_ids]
            batch_labels = torch.tensor(
                [int(labels[i]) for i in batch_ids],
                dtype=torch.long,
                device=self.device,
            )
            logits = self.forward_logits(batch_texts)
            loss = criterion(logits, batch_labels)
            total_loss += float(loss.item()) * len(batch_ids)
            preds = torch.argmax(logits, dim=-1)
            correct += int((preds == batch_labels).sum().item())
            total += len(batch_ids)
        return total_loss / max(1, total), correct / max(1, total)

    @staticmethod
    def generate_pseudo_labels(
        texts: Sequence[str],
        llm: LLMBackend,
        role: str,
        strategies: Sequence[PromptStrategy],
    ) -> list[int]:
        """Generate pseudo-labels for SFT via LLM ICL (Appendix B)."""
        labels: list[int] = []
        n_strat = len(strategies)
        for text in texts:
            prompt = build_pseudo_label_prompt(
                sample_text=text, role=role, strategies=strategies
            )
            raw = llm.generate(prompt, max_tokens=16, temperature=0.0)
            digits = [int(tok) for tok in raw.split() if tok.strip().isdigit()]
            if not digits:
                import re

                found = re.findall(r"\d+", raw)
                digits = [int(found[0])] if found else [0]
            label = max(0, min(n_strat - 1, digits[0]))
            labels.append(label)
        return labels

    def save(self, save_dir: str | Path) -> None:
        """Persist strategy selector weights, tokenizer, and metadata."""
        target = Path(save_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(target))
        self.tokenizer.save_pretrained(str(target))
        meta = {
            "role": self.role,
            "num_strategies": self.num_strategies,
            "is_tiny_local": self._is_tiny_local,
            "max_length": self.config.max_length,
        }
        with (target / "selector_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(
        cls,
        load_dir: str | Path,
        config: StrategySelectorConfig | None = None,
    ) -> "StrategySelector":
        """Load a previously saved StrategySelector checkpoint."""
        src = Path(load_dir)
        with (src / "selector_meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        cfg = StrategySelectorConfig(**(config.__dict__ if config else {}))
        cfg.model_name_or_path = str(src)
        cfg.max_length = int(meta.get("max_length", cfg.max_length))
        return cls(
            num_strategies=int(meta["num_strategies"]),
            config=cfg,
            role=str(meta.get("role", "disguiser")),
        )
