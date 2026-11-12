import pytest

from aerodynamics.qa import Thresholds, check_solution, report
from aerodynamics.solver import ChannelFlow


@pytest.fixture(scope="module")
def dfg_flow(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    return flow


def test_check_solution_passes(dfg_flow):
    result = check_solution(dfg_flow)
    assert result["passed"] and result["failed"] == []
    assert result["metrics"]["mass_balance"] < 1e-12


@pytest.mark.parametrize("name", ["force_agreement", "lift_agreement", "mass_balance"])
def test_check_solution_reports_each_failure(dfg_flow, name):
    # A negative threshold cannot be met, so exactly this check fails.
    result = check_solution(dfg_flow, Thresholds(**{name: -1.0}))
    assert not result["passed"] and result["failed"] == [name]


def test_report_marks_failures():
    def row(change, failed):
        result = {"metrics": {"drag": 1.0}, "passed": not failed, "failed": failed,
                  "cells": 100}
        return {"family": "naca", "index": 0, "drag_change": change,
                "lift_change": 0.0, "production": result,
                "fine": {**result, "metrics": {"drag": 1.0}}}
    text = report([row(0.001, []), row(0.01, []), row(0.001, ["mass_balance"])],
                  reynolds=39.0, tolerance=0.005)
    lines = [line for line in text.splitlines() if line.startswith("| naca")]
    assert [line.endswith("| yes |") for line in lines] == [True, False, False]
    assert "mass_balance" in lines[2]
