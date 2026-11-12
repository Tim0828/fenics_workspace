from aerodynamics.qa import Thresholds, check_solution
from aerodynamics.solver import ChannelFlow


def test_check_solution_passes_and_reports_failures(dfg_mesh):
    geometry, mesh, _, facet_tags = dfg_mesh
    flow = ChannelFlow(mesh, facet_tags, geometry, 1e-3, 0.2)
    flow.solve_steady(0.2)
    result = check_solution(flow)
    assert result["passed"] and result["failed"] == []
    assert result["metrics"]["mass_balance"] < 1e-12
    strict = check_solution(flow, Thresholds(force_agreement=0.0))
    assert not strict["passed"] and strict["failed"] == ["force_agreement"]
