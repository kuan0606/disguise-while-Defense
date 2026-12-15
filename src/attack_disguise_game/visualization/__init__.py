"""Visualization utilities: Matplotlib plots, standalone HTML, and FastAPI app."""

from attack_disguise_game.visualization.frontend import (
    export_static_dashboard,
    render_dashboard_html,
)
from attack_disguise_game.visualization.plots import (
    generate_all_figures,
    plot_benchmark_comparison,
    plot_q_matrix_heatmap,
    plot_training_curves,
)
from attack_disguise_game.visualization.web_app import (
    build_dashboard_payload,
    create_app,
    run_detailed_defense_comparison,
)

__all__ = [
    "build_dashboard_payload",
    "create_app",
    "export_static_dashboard",
    "generate_all_figures",
    "plot_benchmark_comparison",
    "plot_q_matrix_heatmap",
    "plot_training_curves",
    "render_dashboard_html",
    "run_detailed_defense_comparison",
]
