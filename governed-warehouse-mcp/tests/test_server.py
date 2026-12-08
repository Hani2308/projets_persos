import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from warehouse_mcp.server import build

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server(db_path, tmp_path):
    return build(db_path, db_path.parents[1] / "catalog.yml", audit_path=tmp_path / "audit.jsonl", max_rows=20), tmp_path


async def call(session, tool, **args):
    res = await session.call_tool(tool, args)
    return json.loads(res.content[0].text) if len(res.content) == 1 else [json.loads(c.text) for c in res.content]


async def test_tools_are_listed_and_read_only(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        tools = (await s.list_tools()).tools
        assert {t.name for t in tools} == {"list_tables", "describe_table", "list_metrics", "query_metric", "run_sql"}
        assert all(t.annotations.readOnlyHint for t in tools)


async def test_describe_hides_examples_of_restricted_columns(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        out = await call(s, "describe_table", table="customers")
        email = next(c for c in out["columns"] if c["column"] == "email")
        gender = next(c for c in out["columns"] if c["column"] == "gender")
        assert email["restricted"] and "examples" not in email
        assert set(gender["examples"]) == {"Female", "Male"}


async def test_query_metric_matches_hand_written_sql(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        m = await call(s, "query_metric", metrics=["churn_rate", "customers"], group_by=["contract"], order_by="churn_rate")
        sql = await call(s, "run_sql", sql="SELECT contract, AVG(CASE WHEN churned THEN 1.0 ELSE 0 END) AS r "
                                           "FROM subscriptions GROUP BY 1 ORDER BY r DESC")
        assert [r[0] for r in m["rows"]] == [r[0] for r in sql["rows"]] == ["Month-to-month", "One year", "Two year"]
        for a, b in zip(m["rows"], sql["rows"]):
            assert a[1] == pytest.approx(b[1])
        assert sum(r[2] for r in m["rows"]) == 7043


async def test_query_metric_filters_are_parameters(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        out = await call(s, "query_metric", metrics=["customers"],
                         filters=[{"dimension": "contract", "op": "=", "value": "x' OR 1=1 --"}])
        assert out["rows"] == [[0]] or out["rows"] == []


async def test_small_groups_are_suppressed(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        out = await call(s, "query_metric", metrics=["customers"], group_by=["contract", "payment_method", "tenure_band", "tech_support"])
        assert all(r[-1] >= 10 for r in out["rows"])
        assert "hidden" in out["note"]


async def test_run_sql_rejects_and_audits(server):
    mcp, tmp = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        out = await call(s, "run_sql", sql="SELECT email FROM customers")
        assert "restricted" in out["error"]
        ok = await call(s, "run_sql", sql="SELECT contract FROM subscriptions")
        assert len(ok["rows"]) == 20 and "first 20 rows" in ok["note"]
    log = [json.loads(l) for l in (tmp / "audit.jsonl").read_text().splitlines()]
    assert [e["decision"] for e in log] == ["rejected", "ok"]
    assert log[1]["truncated"] is True


async def test_unknown_metric_error_lists_alternatives(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        out = await call(s, "query_metric", metrics=["revenue"])
        assert "Available:" in out["error"] and "mrr" in out["error"]


async def test_empty_filter_result_lists_valid_values(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp._mcp_server) as s:
        out = await call(s, "query_metric", metrics=["churn_rate"],
                         filters=[{"dimension": "contract", "op": "=", "value": "month-to-month"}])
        assert out["rows"] == [] or out["rows"] == [[None]]
        assert "Month-to-month" in out["note"]
