"""Read-only DuckDB access with a hard time limit.

Second line of defence behind guard.py: even if a query slipped past the parser,
the connection cannot write, cannot touch the filesystem or the network, and
cannot turn those settings back on.
"""
import threading
import time

import duckdb


class QueryTimeout(Exception):
    pass


class Warehouse:
    def __init__(self, path, timeout_s=5.0, threads=2, memory_limit="1GB"):
        self.path, self.timeout_s = path, timeout_s
        self.con = duckdb.connect(str(path), read_only=True, config={
            "enable_external_access": False,
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
            "threads": threads,
            "memory_limit": memory_limit,
        })
        try:
            self.con.execute("SET lock_configuration = true")
        except duckdb.InvalidInputException:
            pass  # same file already opened (and locked) earlier in this process
        self._lock = threading.Lock()

    def query(self, sql, params=None):
        with self._lock:
            timer = threading.Timer(self.timeout_s, self.con.interrupt)
            t0 = time.perf_counter()
            timer.start()
            try:
                cur = self.con.execute(sql, params or [])
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except duckdb.InterruptException:
                raise QueryTimeout(f"Query stopped after {self.timeout_s:.0f}s. Aggregate more, or filter first.")
            finally:
                timer.cancel()
            return cols, rows, (time.perf_counter() - t0) * 1000

    def tables(self):
        _, rows, _ = self.query("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY 1")
        return [r[0] for r in rows]

    def columns(self, table):
        _, rows, _ = self.query(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position", [table])
        return rows
