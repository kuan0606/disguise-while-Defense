"""Disguise While Defense: Multi-Agent Attacker-Disguiser Game (IEEE TIFS 2026)."""

from attack_disguise_game.config import ExperimentConfig
from attack_disguise_game.defense.defender import ProtectedLLM
from attack_disguise_game.game.trainer import AttackerDisguiserGameTrainer

__all__ = [
    "AttackerDisguiserGameTrainer",
    "ExperimentConfig",
    "ProtectedLLM",
]
__version__ = "0.1.0"
