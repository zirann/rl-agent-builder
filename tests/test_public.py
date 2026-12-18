"""The public scorecard must reproduce the README and reject a broken sample set."""
import pytest

from rlab.sandbox import DEFAULT_IMAGE
from scripts.scorecard import DATA, check_table, outcomes, table


def test_readme_matches_public_data_and_image():
    readme = (DATA.parent / "README.md").read_text()
    assert f"docker build -t {DEFAULT_IMAGE} sandbox" in readme
    result = table(outcomes(DATA / "episodes.csv"))
    check_table(readme, result)
    with pytest.raises(ValueError, match="README results differ"):
        check_table(readme.replace("E5 minus E4", "E4 minus E5"), result)


@pytest.mark.parametrize("problem", ["Duplicate", "Missing", "Invalid solved flag", "Nonzero reward"])
def test_invalid_scorecard(tmp_path, problem):
    rows = (DATA / "episodes.csv").read_text().splitlines()
    if problem == "Duplicate":
        rows.append(rows[-1])
    elif problem == "Missing":
        rows.pop()
    elif problem == "Invalid solved flag":
        i = next(i for i, row in enumerate(rows) if row.endswith(",1.0,1"))
        rows[i] = rows[i][:-1] + "0"
    else:
        i = next(i for i, row in enumerate(rows) if row.endswith(",no_submission,0.0,0"))
        rows[i] = rows[i].replace(",0.0,0", ",0.5,0")
    path = tmp_path / "corrupt.csv"
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match=problem):
        outcomes(path)


def test_training_source_is_local_before_loading_and_saving(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from pathlib import Path
    from cloud.train_lora import resolve_model

    snapshot = tmp_path / "cached-snapshot"
    snapshot.mkdir()
    processor = snapshot / "preprocessor_config.json"
    processor.write_text("{}")
    calls = []

    def download(repo_id):
        calls.append(repo_id)
        return str(snapshot)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    for name in (str(snapshot), "Qwen/Qwen3.5-4B"):
        assert processor in list(Path(resolve_model(name)).iterdir())
    assert calls == ["Qwen/Qwen3.5-4B"]


def test_fine_tuning_snapshot_and_tables(tmp_path):
    import shutil
    import subprocess
    import sys

    source = DATA.parent / "experiments" / "fine-tuning"
    work = shutil.copytree(source, tmp_path / "f1")
    command = [sys.executable, str(work / "reproduce.py"), "--check"]
    subprocess.run(command, cwd=tmp_path, check=True)

    report = work / "README.md"
    report.write_text(report.read_text().replace("B0 vs Base", "Base vs B0"))
    error = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert error.returncode and "README differs from F1 data: subsets" in error.stderr
    shutil.copyfile(source / report.name, report)

    for path in work.glob("*.csv"):
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
        error = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert error.returncode and f"Changed F1 snapshot: {path.name}" in error.stderr
        shutil.copyfile(source / path.name, path)


def test_f1_historical_primary_interval_before_rounding():
    import runpy

    # The 50th and 51st ordered draws round to the same displayed lower bound.
    f1 = runpy.run_path(str(DATA.parent / "experiments" / "fine-tuning" / "reproduce.py"))
    groups = f1["read"]("confirmatory-results.csv", f1["CONFIRM"], 16, 2)
    delta = {k: float(row["reward"]) - float(groups["Base"][k]["reward"])
             for k, row in groups["B0"].items()}
    expected = (-0.09813842900753007, -0.3437421357928379, 0.14746527777777776)
    assert f1["paired_interval"](delta) == pytest.approx(expected, abs=1e-14)
