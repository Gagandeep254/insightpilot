import json

from fakes import ScriptedLLM, text, tool_call

from insightpilot.models import AnalysisPlan, AnalysisStep, Review
from insightpilot.orchestrator import Orchestrator

PLAN = AnalysisPlan(
    is_answerable=True, clarification="", objective="Explain the revenue change",
    hypotheses=["Prices rose"], steps=[AnalysisStep(description="Compare", tables=["orders"])],
)
SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status"
FINDING = dict(headline="Most orders complete", evidence="see query", metric="n",
               confidence="high")


def analyst_script():
    return [
        tool_call("run_sql", "t1", sql=SQL, purpose="Order mix"),
        tool_call("create_chart", "t2", title="Orders by status", chart_type="bar", sql=SQL,
                  x="status", y="n", color=""),
        tool_call("record_finding", "t3", **FINDING),
        text("Done."),
    ]


def make(settings, db, completions, structured):
    llm = ScriptedLLM(completions, structured)
    return Orchestrator(settings, db, llm_factory=lambda: llm), llm


def test_happy_path(settings, db):
    approved = Review(approved=True, issues=[], summary="Good")
    orch, llm = make(settings, db, analyst_script() + [text("## Answer\nReport")],
                     {AnalysisPlan: [PLAN], Review: [approved]})
    events = []
    report = orch.run("Why?", on_event=lambda s, m: events.append(s))

    assert report.status == "completed"
    assert report.report_markdown.startswith("## Answer")
    assert [f.headline for f in report.findings] == ["Most orders complete"]
    assert report.charts[0].data and report.charts[0].color is None
    assert report.queries[0].row_count == 3
    assert report.revisions == 0
    assert events[0] == "plan" and events[-1] == "done"
    assert (settings.runs_dir / f"{report.run_id}.json").exists()

    # The SQL result was fed back to the model as a tool_result.
    second_call = [c for c in llm.calls if c["kind"] == "complete"][1]
    tool_result = second_call["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and not tool_result["is_error"]
    assert json.loads(tool_result["content"])["row_count"] == 3


def test_sql_errors_are_returned_to_the_model(settings, db):
    completions = [
        tool_call("run_sql", "bad", sql="DELETE FROM orders", purpose="oops"),
        *analyst_script(),
        text("report"),
    ]
    orch, llm = make(settings, db, completions,
                     {AnalysisPlan: [PLAN], Review: [Review(approved=True, issues=[],
                                                            summary="ok")]})
    report = orch.run("Why?")
    assert report.queries[0].error
    second_call = [c for c in llm.calls if c["kind"] == "complete"][1]
    err = second_call["messages"][-1]["content"][0]
    assert err["is_error"] and "SELECT" in err["content"]


def test_critic_rejection_triggers_revision(settings, db):
    rejected = Review(approved=False, issues=["Number not supported"], summary="Fix it")
    approved = Review(approved=True, issues=[], summary="Fixed")
    completions = analyst_script() + [
        tool_call("record_finding", "t9", **{**FINDING, "headline": "Corrected"}),
        text("Revised."),
        text("report"),
    ]
    orch, _ = make(settings, db, completions,
                   {AnalysisPlan: [PLAN], Review: [rejected, approved]})
    report = orch.run("Why?")
    assert report.revisions == 1
    assert [f.headline for f in report.findings] == ["Corrected"]
    assert report.review.approved


def test_unanswerable_question_short_circuits(settings, db):
    plan = PLAN.model_copy(update={"is_answerable": False,
                                   "clarification": "We have no competitor data."})
    orch, llm = make(settings, db, [], {AnalysisPlan: [plan]})
    report = orch.run("What are competitors charging?")
    assert report.status == "needs_clarification"
    assert "competitor" in report.report_markdown
    assert len(llm.calls) == 1


def test_step_budget_is_enforced(settings, db):
    # The agent never stops calling tools on its own; the loop must cut it off.
    loop = [tool_call("record_finding", "f0", **FINDING)]
    loop += [tool_call("run_sql", f"t{i}", sql=SQL, purpose="again") for i in range(5)]
    completions = loop + [text("Forced summary"), text("report")]
    orch, llm = make(settings, db, completions,
                     {AnalysisPlan: [PLAN], Review: [Review(approved=True, issues=[],
                                                            summary="")]})
    report = orch.run("Why?")
    assert len(report.queries) == settings.max_agent_steps - 1
    budget_msg = [c for c in llm.calls if c["kind"] == "complete"][-2]["messages"][-1]
    assert any(b.get("type") == "text" for b in budget_msg["content"])


def test_planner_is_asked_again_when_it_declines_a_year_inside_the_data(settings, db):
    wrong = PLAN.model_copy(update={"is_answerable": False,
                                    "clarification": "The data only covers 2025-01-01 to "
                                                     "2026-06-30, so 2025 can't be answered."})
    orch, llm = make(settings, db, analyst_script() + [text("Report")],
                     {AnalysisPlan: [wrong, PLAN],
                      Review: [Review(approved=True, issues=[], summary="ok")]})
    report = orch.run("Which region had the highest net revenue in 2025?")
    assert report.status != "needs_clarification"
    assert [c["kind"] for c in llm.calls[:2]] == ["structured", "structured"]


def test_a_year_outside_the_data_is_still_declined(settings, db):
    plan = PLAN.model_copy(update={"is_answerable": False,
                                   "clarification": "The data starts in 2025."})
    orch, llm = make(settings, db, [], {AnalysisPlan: [plan]})
    assert orch.run("What was revenue in 2023?").status == "needs_clarification"
    assert len(llm.calls) == 1
