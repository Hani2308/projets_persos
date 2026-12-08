"""Metric queries compiled from catalog.yml.

The agent picks metric and dimension *names*; the SQL comes from the catalog, and
filter values are bound as parameters. So there is nothing for the model to get
wrong in the SQL itself, and the definition of "churn rate" is the same every time.
"""
OPS = {"=": "=", "!=": "<>", ">": ">", ">=": ">=", "<": "<", "<=": "<=", "in": "IN"}


class SemanticError(Exception):
    pass


class SemanticLayer:
    def __init__(self, spec):
        self.base = spec["from"]
        self.metrics = spec["metrics"]
        self.dimensions = spec["dimensions"]
        self.min_group_size = spec.get("min_group_size", 0)

    def describe(self):
        return {
            "metrics": {k: v.get("description", "") for k, v in self.metrics.items()},
            "dimensions": {k: v.get("description", "") for k, v in self.dimensions.items()},
            "filter_operators": list(OPS),
            "min_group_size": self.min_group_size,
        }

    def compile(self, metrics, group_by=(), filters=(), order_by=None, descending=True, limit=100):
        if not metrics:
            raise SemanticError("Ask for at least one metric. Call list_metrics to see them.")
        for m in metrics:
            if m not in self.metrics:
                raise SemanticError(f"Unknown metric '{m}'. Available: {', '.join(self.metrics)}.")
        for d in group_by:
            if d not in self.dimensions:
                raise SemanticError(f"Unknown dimension '{d}'. Available: {', '.join(self.dimensions)}.")

        select = [f"{self.dimensions[d]['sql']} AS {d}" for d in group_by]
        select += [f"{self.metrics[m]['sql']} AS {m}" for m in metrics]
        select.append(f"{self.metrics['customers']['sql']} AS _group_size")

        where, params = [], []
        for f in filters:
            dim, op, value = f.get("dimension"), str(f.get("op", "=")).lower(), f.get("value")
            if dim not in self.dimensions:
                raise SemanticError(f"Unknown filter dimension '{dim}'.")
            if op not in OPS:
                raise SemanticError(f"Unsupported operator '{op}'. Use one of {list(OPS)}.")
            if op == "in":
                values = value if isinstance(value, list) else [value]
                where.append(f"{self.dimensions[dim]['sql']} IN ({', '.join('?' for _ in values)})")
                params.extend(values)
            else:
                where.append(f"{self.dimensions[dim]['sql']} {OPS[op]} ?")
                params.append(value)

        sql = f"SELECT {', '.join(select)} FROM {self.base}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        if group_by:
            sql += " GROUP BY " + ", ".join(str(i + 1) for i in range(len(group_by)))
        if order_by:
            if order_by not in metrics and order_by not in group_by:
                raise SemanticError("order_by must be one of the requested metrics or dimensions.")
            sql += f" ORDER BY {order_by} {'DESC' if descending else 'ASC'}"
        sql += f" LIMIT {int(min(max(limit, 1), 1000))}"
        return sql, params

    def suppress_small_groups(self, cols, rows):
        i = cols.index("_group_size")
        kept = [r for r in rows if r[i] is None or r[i] >= self.min_group_size]
        keep_cols = [c for c in cols if c != "_group_size"]
        kept = [tuple(v for j, v in enumerate(r) if j != i) for r in kept]
        return keep_cols, kept, len(rows) - len(kept)
