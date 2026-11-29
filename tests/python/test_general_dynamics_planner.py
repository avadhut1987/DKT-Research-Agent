from dkt_agent.research_orchestrator import CAPABILITIES, build_research_plan


def test_standard_map_uses_general_dynamics_engine():
    plan = build_research_plan(
        "Analyze the standard map for Birkhoff averages, dense exploration, and mixing."
    )
    assert plan["research_intent"] == "general_dynamical_system_analysis"
    assert any(
        stage["tool"] == "analyze_user_defined_dynamics"
        for stage in plan["workflow"]
    )
    assert "mean_ergodicity_langchain_tool" not in plan["available_capabilities"]


def test_paper_link_plan_inspects_source_before_model_analysis():
    plan = build_research_plan(
        "Investigate the dynamics described in arXiv:2401.01234."
    )
    tools = [stage["tool"] for stage in plan["workflow"]]
    assert tools[0] == "search_theoretical_literature"
    assert "analyze_user_defined_dynamics" in tools


def test_dkt_hierarchy_question_remains_on_specialist_workflow():
    plan = build_research_plan("Investigate the DKT ergodic hierarchy.")
    assert plan["research_intent"] == "ergodic_hierarchy"
    assert all(
        stage["tool"] != "analyze_user_defined_dynamics"
        for stage in plan["workflow"]
    )


def test_dense_exploration_is_a_distinct_intent():
    plan = build_research_plan(
        "Study dense trajectory exploration for my user-defined map."
    )
    assert plan["research_intent"] == "general_dynamical_system_analysis"
