"""The verified report and the check of model-written reports (review 3, I7). No Docker."""
from rlab.report import check_narrative, experiments, render


def tool(name, version, trial, reward, standard, relabeled, status="ok"):
    runs = [{"name": "standard", "status": "ok" if standard is not None else "code_error", "mean_return": standard,
             "score": 0.0, "train_steps": 100},
            {"name": "relabeled", "status": "ok" if relabeled is not None else "code_error", "mean_return": relabeled,
             "score": 0.0, "train_steps": 100}]
    return {"type": "tool", "name": name, "status": status, "turn": trial,
            "data": {"version": version, "trial": trial, "budget": 1000,
                     "verdict": {"reward": reward, "solved": reward == 1.0, "runs": runs}}}


EVENTS = [tool("run_experiment", 2, 1, 0.0, -500.0, -500.0),
          tool("run_experiment", 3, 2, 0.5, -150.0, -120.0),
          tool("run_experiment", 4, 3, 1.0, -90.0, -95.0),
          tool("run_experiment", 5, 4, 0.0, None, None),
          tool("submit", 4, None, 1.0, -91.0, -93.0)]


def report(*rows):
    return "\n".join(["| Version | Change | Dev score | Standard mean | Relabeled mean |", "|---|---|---|---|---|", *rows])


def kinds(text):
    return [(f["version"], f["kind"]) for f in check_narrative(text, EVENTS)["findings"]]


def test_correct_rows_pass_including_failed_runs_and_the_submission():
    assert kinds(report("| v2 | first | 0.00 | -500.00 | -500.00 |", "| 3 | tuned | 0.50 | −150.0 | −120.0 |",
                        "| v4 | final | 1.00 | -90.00 | -95.00 |", "| v5 | broken | 0.00 | code error | code error |",
                        "| v4 (submitted) | hidden | 1.00 | -91.00 | -93.00 |")) == []


def test_swapped_columns_wrong_scores_drifted_versions_and_invented_experiments_are_flagged():
    assert kinds(report("| v4 | final | 1.00 | -95.00 | -90.00 |")) == [(4, "standard and relabeled swapped")]
    assert kinds(report("| v3 | tuned | 0.76 | -150.00 | -120.00 |")) == [(3, "score matches none of this version's results")]
    drifted = check_narrative(report("| v2 | tuned | 0.50 | -150.00 | -120.00 |"), EVENTS)["findings"]
    assert [f["kind"] for f in drifted] == ["score matches none of this version's results"]  # one finding per row
    assert drifted[0]["matches_version"] == [3]  # the numbers belong to version 3
    assert kinds(report("| v6 | never run | 1.00 | — | — |")) == [(6, "development score for a version never tested")]
    assert kinds(report("| v6 | never run | 0.00 | n/a | n/a |")) == [(6, "untested version listed with a score of 0")]


def example_events():
    # Minimal regression fixture. No model transcript is needed to check these two rows.
    a = tool("run_experiment", 10, 7, 1.0, 92.09, 93.31)
    a["data"]["budget"] = 50000
    return [{"type": "start", "task_id": "mcc-improve", "model": "scripted"}, a,
            tool("run_experiment", 11, 8, 0.5, 10.0, 12.0),
            tool("submit", 12, None, 1.0, 95.0, 94.0),
            {"type": "end", "status": "submitted", "solved": True, "reward": 1.0}]


def test_swapped_means_and_untested_development_version():
    text = report("| v10 | test | 1.00 | 93.31 | 92.09 |",
                  "| v12 | untested | 1.00 | 95.00 | 94.00 |")
    found = [(f["version"], f["kind"]) for f in check_narrative(text, example_events())["findings"]]
    assert found == [(10, "standard and relabeled swapped"), (12, "development score for a version never tested")]


def test_the_verified_report_lists_every_experiment_by_number_and_version():
    events = example_events()
    facts = experiments(events)
    assert [(f["number"], f["version"]) for f in facts if f["kind"] == "experiment"][-2:] == [(7, 10), (8, 11)]
    page = render(events)
    assert "| experiment 7 | 10 | 50000 | 1.000 | yes | ok, 92.09 | ok, 93.31 |" in page
    assert "| **submission** | 12 |" in page


def test_a_row_must_come_from_one_experiment_and_match_to_its_printed_precision():
    """Review 4, I6: the check accepted a row whose score came from one experiment and returns from another of the
    same version, and an integer 0 passed for 0.67 because the tolerance was a whole printed unit."""
    # Minimal regression fixture: one episode's experiments and submission as numbers, without its transcript.
    events = [tool("run_experiment", 1, 1, 0.0, None, None), tool("run_experiment", 2, 2, 0.4168, 211.2, 500.0),
              tool("run_experiment", 2, 3, 0.2817, 150.1, 500.0), tool("run_experiment", 2, 4, 1.0, 500.0, 500.0),
              tool("submit", 2, None, 0.6698, 500.0, 325.65)]
    head = "| Version | Standard | Relabeled | Score |\n|---|---|---|---|\n"
    stitched = check_narrative(head + "| v2 | 500.00 | 325.65 | 1.000 |\n", events)["findings"]
    assert [f["kind"] for f in stitched] == ["score and returns come from different experiments"]
    assert check_narrative(head + "| v2 | 500.00 | 325.65 | 0 |\n", events)["findings"][0]["matches_version"] == []
    assert check_narrative(head + "| v2 | 500.00 | 325.65 | 0.670 |\n", events)["findings"] == []  # the submission
