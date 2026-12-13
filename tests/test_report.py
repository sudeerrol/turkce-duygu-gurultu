import shutil
from pathlib import Path

import pandas as pd

from trsent.cli import main
from trsent.experiments.report_exp import md_table

REPO = Path(__file__).resolve().parents[1]


def test_md_table():
    t = md_table(pd.DataFrame({"a": ["x|y"], "b": [0.123456]}), 3)
    assert t.splitlines() == ["| a | b |", "|---|---|", "| x\\|y | 0.123 |"]


def test_report_sections(tmp_path):
    assert main(["report", "--root", str(tmp_path)]) == 0
    assert "## " not in (tmp_path / "reports" / "sonuclar.md").read_text(encoding="utf-8")
    shutil.copytree(REPO / "results" / "ttc", tmp_path / "results" / "ttc")
    assert main(["report", "--root", str(tmp_path)]) == 0
    text = (tmp_path / "reports" / "sonuclar.md").read_text(encoding="utf-8")
    assert "## 8. Ek görev: TTC-3600" in text and "| LinearSVC |" in text
