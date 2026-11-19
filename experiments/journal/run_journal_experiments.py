"""
FlowGuard Master Journal Experiment Suite Runner
================================================

Orchestrates the complete publication experimental campaign:
- Exp 1: Sampling Generalization (Unseen Rates & Extrapolation)
- Exp 2: Dynamic Sampling Rate Drift & Zero-Retraining Adaptation
- Exp 3: Sampling Robustness (Bursts & Asymmetry)
- Exp 4: Cost Sensitivity & Operational Risk Analysis
- Exp 5: Systematic Component Ablations
- Exp 6: Probability Calibration & Reliability Assessment
- Exp 7: Computational Efficiency & Profiling
- Figure Generation: Publication-grade vector PDF + 300 DPI PNG figures

Usage:
  python experiments/journal/run_journal_experiments.py --fast
  python experiments/journal/run_journal_experiments.py --full
  python experiments/journal/run_journal_experiments.py --only-figures
"""

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from experiments.journal.exp1_unseen_rates import run_exp1
from experiments.journal.exp2_rate_drift import run_exp2
from experiments.journal.exp3_burst_loss import run_exp3
from experiments.journal.exp4_cost_sensitivity import run_exp4
from experiments.journal.exp5_ablations import run_exp5
from experiments.journal.exp6_calibration import run_exp6
from experiments.journal.exp7_efficiency import run_exp7
from experiments.journal.generate_figures import generate_all_figures

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("FlowGuardJournalRunner")


def main():
    parser = argparse.ArgumentParser(description="FlowGuard Master Journal Experiment Suite")
    parser.add_argument("--fast", action="store_true", help="Run quick sanity verification (2 seeds, smaller subsets)")
    parser.add_argument("--full", action="store_true", help="Run full journal evaluation (5 seeds, full sweeps)")
    parser.add_argument("--exp", type=str, default=None, choices=["exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7"], help="Run single experiment")
    parser.add_argument("--only-figures", action="store_true", help="Skip experiments and re-render figures from existing results")
    parser.add_argument("--results-dir", type=str, default="experiments/results_journal", help="Directory to save CSV/JSON results")
    parser.add_argument("--figures-dir", type=str, default="experiments/journal/figures", help="Directory to save figures")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    if args.only_figures:
        logger.info("Generating publication figures from existing results...")
        generate_all_figures(results_dir=args.results_dir, fig_dir=args.figures_dir)
        logger.info("Done.")
        return

    is_fast = args.fast or (not args.full)
    seeds = [42, 101] if is_fast else [42, 101, 202, 303, 404]
    n_eval = 600 if is_fast else 2000
    mc_samples = 15 if is_fast else 25

    logger.info(f"=== FlowGuard Journal Experiment Runner Started (Mode: {'FAST' if is_fast else 'FULL'}) ===")
    logger.info(f"Configuration: Seeds={seeds}, Test Subset={n_eval}, MC Samples={mc_samples}")
    t_start = time.perf_counter()

    # Exp 1: Unseen Rates
    if args.exp in [None, "exp1"]:
        logger.info(">>> Running Experiment 1: Unseen Sampling Rates & Generalization...")
        rates_exp1 = [1.0, 0.05, 0.015, 0.005] if is_fast else [1.0, 0.10, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.005, 0.002]
        run_exp1(output_dir=args.results_dir, seeds=seeds, rates=rates_exp1, test_subset=n_eval, mc_samples=mc_samples)

    # Exp 2: Rate Drift
    if args.exp in [None, "exp2"]:
        logger.info(">>> Running Experiment 2: Dynamic Sampling Rate Drift...")
        rates_exp2 = [0.05, 0.02, 0.005] if is_fast else [0.05, 0.03, 0.02, 0.01, 0.005]
        run_exp2(output_dir=args.results_dir, seeds=seeds, actual_rates=rates_exp2, test_subset=n_eval, mc_samples=mc_samples)

    # Exp 3: Sampling Robustness (Bursts & Asymmetry)
    if args.exp in [None, "exp3"]:
        logger.info(">>> Running Experiment 3: Sampling Robustness (Bursts & Asymmetry)...")
        run_exp3(output_dir=args.results_dir, seeds=seeds, test_subset=n_eval, mc_samples=mc_samples)

    # Exp 4: Cost Sensitivity
    if args.exp in [None, "exp4"]:
        logger.info(">>> Running Experiment 4: Cost Sensitivity & Operational Risk...")
        fn_costs = [10.0, 50.0] if is_fast else [5.0, 10.0, 20.0, 50.0, 100.0]
        inv_costs = [0.15, 1.0] if is_fast else [0.05, 0.15, 0.50, 1.0, 2.0]
        run_exp4(output_dir=args.results_dir, seeds=seeds, fn_costs=fn_costs, inv_costs=inv_costs, test_subset=n_eval, mc_samples=mc_samples)

    # Exp 5: Ablations
    if args.exp in [None, "exp5"]:
        logger.info(">>> Running Experiment 5: Systematic Component Ablations...")
        run_exp5(output_dir=args.results_dir, seeds=seeds, test_subset=n_eval)

    # Exp 6: Calibration
    if args.exp in [None, "exp6"]:
        logger.info(">>> Running Experiment 6: Probability Calibration & Reliability...")
        rates_exp6 = [1.0, 0.05, 0.01] if is_fast else [1.0, 0.10, 0.05, 0.01]
        run_exp6(output_dir=args.results_dir, seeds=seeds, rates=rates_exp6, test_subset=n_eval, mc_samples=mc_samples)

    # Exp 7: Efficiency
    if args.exp in [None, "exp7"]:
        logger.info(">>> Running Experiment 7: Computational Efficiency & Profiling...")
        m_sweep = [1, 5, 20] if is_fast else [1, 5, 10, 20, 50, 100]
        run_exp7(output_dir=args.results_dir, test_subset=n_eval, m_sweep=m_sweep)

    # Generate Figures
    logger.info(">>> Generating publication-ready figures (PDF + PNG)...")
    generate_all_figures(results_dir=args.results_dir, fig_dir=args.figures_dir)

    total_time = time.perf_counter() - t_start
    logger.info(f"=== FlowGuard Journal Experiment Suite Completed Successfully in {total_time:.2f}s ===")


if __name__ == "__main__":
    main()
