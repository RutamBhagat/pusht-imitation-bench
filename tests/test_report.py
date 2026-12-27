"""CPU-only unit and integration tests for automated benchmark reporting & plotting."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pusht_bench.report import (
    CORE_BENCHMARK_IDS,
    generate_report,
    load_eval_results,
    render_markdown_tables,
)
from pusht_bench.schemas import SeedMismatchError
from pusht_bench.stats import mcnemar_exact

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def test_load_eval_results_validates_all_committed_runs() -> None:
    results = load_eval_results(RESULTS_DIR)
    assert len(results) >= 24
    for core_id in CORE_BENCHMARK_IDS:
        assert core_id in results
    seeds = results["bc_mlp_clean"].seeds
    assert seeds == list(range(50))


def test_load_eval_results_rejects_seed_mismatch(tmp_path: Path) -> None:
    src_a = RESULTS_DIR / "bc_mlp_clean.json"
    src_b = RESULTS_DIR / "act_c20_a8_noaug_clean.json"
    (tmp_path / src_a.name).write_text(src_a.read_text(encoding="utf-8"), encoding="utf-8")

    altered = json.loads(src_b.read_text(encoding="utf-8"))
    altered["seeds"] = [s + 100 for s in altered["seeds"]]
    for ep, new_seed in zip(altered["episodes"], altered["seeds"], strict=True):
        ep["seed"] = new_seed
    (tmp_path / src_b.name).write_text(json.dumps(altered), encoding="utf-8")

    with pytest.raises(SeedMismatchError):
        load_eval_results(tmp_path)


def test_generate_report_creates_all_figures_and_matches_stats(tmp_path: Path) -> None:
    fig_dir = tmp_path / "assets"
    summary_json = tmp_path / "report_summary.json"
    md_out = tmp_path / "tables.md"

    report = generate_report(
        results_dir=RESULTS_DIR,
        assets_dir=fig_dir,
        summary_json_out=summary_json,
        markdown_out=md_out,
        n_bootstrap=2_000,
    )

    assert report.n_runs >= 24
    assert report.seeds == list(range(50))

    expected_figs = (
        "benchmark_comparison.png",
        "reward_ecdf.png",
        "latency_pareto.png",
        "perturbation_robustness.png",
        "rtc_delay_mitigation.png",
        "multiseed_variance.png",
    )
    for fname in expected_figs:
        fpath = fig_dir / fname
        assert fpath.is_file(), f"Missing generated figure {fname}"
        assert fpath.stat().st_size > 15_000, f"Figure {fname} appears empty or truncated"

    assert summary_json.is_file()
    summary_payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary_payload["n_runs"] == report.n_runs
    assert len(summary_payload["paired_comparisons"]) >= 18

    # Cross-check McNemar exact p-value for Diffusion DDIM-20 vs ACT c=20 a=8
    results = load_eval_results(RESULTS_DIR)
    expected_mc = mcnemar_exact(
        [e.success for e in results["diffusion_ddim20_clean"].episodes],
        [e.success for e in results["act_c20_a8_noaug_clean"].episodes],
    )
    main_comp = next(
        c
        for c in report.paired_comparisons
        if c.run_a == "diffusion_ddim20_clean" and c.run_b == "act_c20_a8_noaug_clean"
    )
    assert main_comp.mcnemar_p_value == pytest.approx(expected_mc.p_value, abs=1e-12)
    assert main_comp.success_diff_pp == pytest.approx(20.0, abs=1e-9)

    md_text = render_markdown_tables(report)
    assert "Diffusion EMA (DDIM-20)" in md_text
    assert "64.0%" in md_text
    assert "44.0%" in md_text
    assert md_out.read_text(encoding="utf-8") == md_text


def test_report_cli_runs_cleanly_on_cpu(tmp_path: Path) -> None:
    fig_dir = tmp_path / "figs"
    summary_json = tmp_path / "summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pusht_bench.cli",
            "report",
            "--results-dir",
            str(RESULTS_DIR),
            "--assets-dir",
            str(fig_dir),
            "--summary-json",
            str(summary_json),
            "--n-bootstrap",
            "1000",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert (fig_dir / "benchmark_comparison.png").is_file()
    assert (fig_dir / "perturbation_robustness.png").is_file()
    assert (fig_dir / "rtc_delay_mitigation.png").is_file()
    assert (fig_dir / "multiseed_variance.png").is_file()
    assert summary_json.is_file()
