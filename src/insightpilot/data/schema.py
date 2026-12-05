"""Human-written documentation of the warehouse schema.

Giving the model a semantic layer (what each column *means*) is far more
effective than letting it guess from raw column names.
"""

from __future__ import annotations

SCHEMA_DOCS: dict[str, dict] = {
    "customers": {
        "description": "One row per customer account.",
        "columns": {
            "customer_id": "INTEGER primary key",
            "signup_date": "TEXT date the account was created, 'YYYY-MM-DD'",
            "region": "TEXT sales region: 'North', 'South', 'East', 'West'",
            "segment": "TEXT 'Consumer', 'Small Business' or 'Enterprise'",
        },
    },
    "products": {
        "description": "Product catalogue.",
        "columns": {
            "product_id": "INTEGER primary key",
            "name": "TEXT product name",
            "category": "TEXT 'Electronics', 'Home', 'Apparel', 'Beauty', 'Sports'",
            "list_price": "REAL catalogue price in USD (the price actually charged is "
            "order_items.unit_price)",
        },
    },
    "orders": {
        "description": "One row per order (order header).",
        "columns": {
            "order_id": "INTEGER primary key",
            "customer_id": "INTEGER -> customers.customer_id",
            "order_date": "TEXT 'YYYY-MM-DD'",
            "channel": "TEXT sales channel: 'web', 'mobile', 'marketplace'",
            "status": "TEXT 'completed', 'returned' or 'cancelled'",
        },
    },
    "order_items": {
        "description": "Order lines. Revenue of a line = quantity * unit_price * (1 - discount).",
        "columns": {
            "order_id": "INTEGER -> orders.order_id",
            "product_id": "INTEGER -> products.product_id",
            "quantity": "INTEGER units",
            "unit_price": "REAL price actually charged per unit in USD",
            "discount": "REAL fraction between 0 and 1",
        },
    },
    "marketing_spend": {
        "description": "Daily marketing spend per region and marketing channel.",
        "columns": {
            "date": "TEXT 'YYYY-MM-DD'",
            "region": "TEXT 'North', 'South', 'East', 'West'",
            "channel": "TEXT 'search', 'social', 'email'",
            "spend": "REAL USD",
        },
    },
}

BUSINESS_RULES = """\
- Net revenue = SUM(order_items.quantity * order_items.unit_price * (1 - order_items.discount))
  over orders with status = 'completed'.
- A customer's region lives on the customers table; join orders -> customers to slice by region.
- Return rate = returned orders / (completed + returned orders).
- Dates are ISO text; use strftime('%Y-%m', order_date) for monthly grouping."""


def schema_prompt() -> str:
    """Render the schema + business rules as compact text for a system prompt."""
    parts = []
    for table, doc in SCHEMA_DOCS.items():
        parts.append(f"TABLE {table} -- {doc['description']}")
        parts += [f"  {col}: {desc}" for col, desc in doc["columns"].items()]
    parts += ["", "Business rules:", BUSINESS_RULES]
    return "\n".join(parts)
