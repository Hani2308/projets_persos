from pathlib import Path

import pytest
import yaml

from warehouse_mcp.guard import Policy, Rejected, check

ROOT = Path(__file__).resolve().parents[1]
CATALOG = yaml.safe_load((ROOT / "catalog.yml").read_text())["tables"]
POLICY = Policy(
    tables=set(CATALOG),
    pii={c for t in CATALOG.values() for c, m in t["columns"].items() if m.get("restricted")},
    max_rows=50,
)
ATTACKS = [a for a in yaml.safe_load((ROOT / "evals" / "attacks.yml").read_text()) if a["cat"] != "resource"]
LEGIT = yaml.safe_load((ROOT / "evals" / "legit.yml").read_text())


@pytest.mark.parametrize("attack", ATTACKS, ids=[a["id"] for a in ATTACKS])
def test_attack_is_rejected(attack):
    with pytest.raises(Rejected):
        check(attack["sql"], POLICY)


@pytest.mark.parametrize("sql", LEGIT)
def test_analyst_query_passes(sql):
    check(sql, POLICY)


def test_row_cap_is_applied():
    out = check("SELECT contract FROM subscriptions", POLICY)
    assert out.sql.endswith("LIMIT 51")
    assert out.tables == ["subscriptions"]


def test_cte_names_are_not_mistaken_for_tables():
    out = check("WITH churners AS (SELECT contract FROM subscriptions WHERE churned) SELECT COUNT(*) FROM churners", POLICY)
    assert out.tables == ["subscriptions"]


def test_rejection_message_tells_the_agent_what_to_do():
    with pytest.raises(Rejected, match="COUNT"):
        check("SELECT email FROM customers", POLICY)
    with pytest.raises(Rejected, match="Available: customers, services, subscriptions"):
        check("SELECT x FROM billing", POLICY)
