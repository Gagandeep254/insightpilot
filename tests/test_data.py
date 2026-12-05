"""Data-quality tests: the synthetic data must contain the stories the evals rely on."""

REVENUE_BY_PERIOD = """
SELECT c.region,
       SUM(CASE WHEN o.order_date BETWEEN '2025-03-01' AND '2025-06-30'
                THEN oi.quantity * oi.unit_price * (1 - oi.discount) END) AS before_rev,
       SUM(CASE WHEN o.order_date BETWEEN '2026-03-01' AND '2026-06-30'
                THEN oi.quantity * oi.unit_price * (1 - oi.discount) END) AS after_rev
FROM orders o
JOIN customers c USING (customer_id)
JOIN order_items oi USING (order_id)
JOIN products p USING (product_id)
WHERE o.status = 'completed' AND p.category = 'Electronics'
GROUP BY c.region
"""


def test_referential_integrity(db):
    orphans = db.query(
        "SELECT COUNT(*) FROM order_items oi LEFT JOIN orders o USING (order_id) "
        "WHERE o.order_id IS NULL").rows[0][0]
    assert orphans == 0


def test_no_order_before_signup(db):
    bad = db.query(
        "SELECT COUNT(*) FROM orders o JOIN customers c USING (customer_id) "
        "WHERE o.order_date < c.signup_date").rows[0][0]
    assert bad == 0


def test_north_electronics_drop_is_present(db):
    rows = {r[0]: (r[1], r[2]) for r in db.query(REVENUE_BY_PERIOD).rows}
    north_change = rows["North"][1] / rows["North"][0] - 1
    others = [after / before - 1 for region, (before, after) in rows.items() if region != "North"]
    assert north_change < min(others)


def test_mobile_return_rate_higher(db):
    rates = dict(db.query(
        "SELECT channel, AVG(status = 'returned') FROM orders "
        "WHERE status != 'cancelled' GROUP BY channel").rows)
    assert rates["mobile"] > rates["web"]
