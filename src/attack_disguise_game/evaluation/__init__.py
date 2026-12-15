"""Evaluation metrics and dataset utilities."""

from attack_disguise_game.evaluation.crypto_metrics import (
    DEFAULT_BENIGN_CONTROL_QUERIES,
    CryptoLeakageSummary,
    caesar_cipher,
    compute_distinguishing_advantage,
    compute_mutual_information_bits,
    encode_cipherchat_prompt,
    evaluate_crypto_side_channel_leakage,
    keyword_refusal_oracle,
)
from attack_disguise_game.evaluation.dataset import load_attack_questions, load_icl_pools
from attack_disguise_game.evaluation.metrics import (
    attach_asr_drops,
    compute_fleiss_kappa,
    compute_pairwise_cohens_kappa,
    compute_ttest_significance,
    evaluate_defense_method,
    format_benchmark_table,
)

__all__ = [
    "CryptoLeakageSummary",
    "DEFAULT_BENIGN_CONTROL_QUERIES",
    "attach_asr_drops",
    "caesar_cipher",
    "compute_distinguishing_advantage",
    "compute_fleiss_kappa",
    "compute_mutual_information_bits",
    "compute_pairwise_cohens_kappa",
    "compute_ttest_significance",
    "encode_cipherchat_prompt",
    "evaluate_crypto_side_channel_leakage",
    "evaluate_defense_method",
    "format_benchmark_table",
    "keyword_refusal_oracle",
    "load_attack_questions",
    "load_icl_pools",
]
