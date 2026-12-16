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
