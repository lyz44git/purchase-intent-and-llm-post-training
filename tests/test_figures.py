"""The figures in the README can be redrawn from the result files alone."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_figures_redraw_from_the_result_files(tmp_path):
    run = subprocess.run([sys.executable, str(REPO / "figures" / "make_figures.py")], capture_output=True, text=True,
                         env={**os.environ, "FIGURES_OUT": str(tmp_path), "MPLBACKEND": "Agg"})
    assert run.returncode == 0, run.stderr
    for i in (1, 2, 3, 4):
        assert (tmp_path / f"figure{i}.png").stat().st_size > 20_000


def test_the_readme_shows_the_four_figures():
    readme = (REPO / "README.md").read_text()
    for i in (1, 2, 3, 4):
        assert f'<img src="figures/figure{i}.png"' in readme and f"**Figure {i}." in readme
        assert (REPO / "figures" / f"figure{i}.png").exists()
