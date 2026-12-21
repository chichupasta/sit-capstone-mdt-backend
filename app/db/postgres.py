"""
Shared PostgreSQL access. Generic: knows nothing about any project's tables.

Database()                      -> the default database from settings (DB_* variables)
Database(database="other_db")   -> another database (or host/port/user/password)
Instances with the same settings share ONE connection pool. The pool is created on first use,
not at import time, and callers wait for a free connection instead of getting a PoolError.
"""
import threading
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

from psycopg2 import pool as psycopg2_pool
from psycopg2.extras import RealDictCursor

from app.core.config import get_settings


class Database:
    _pools: Dict[tuple, Tuple[psycopg2_pool.ThreadedConnectionPool, threading.BoundedSemaphore]] = {}
    _lock = threading.Lock()

    def __init__(self, host: Optional[str] = None, port: Optional[int] = None,
                 database: Optional[str] = None, user: Optional[str] = None,
                 password: Optional[str] = None,
                 minconn: Optional[int] = None, maxconn: Optional[int] = None):
        s = get_settings()
        self.config = {
            "host":     host     or s.db_host,
            "port":     port     or s.db_port,
            "database": database or s.db_name,
            "user":     user     or s.db_user,
            "password": s.db_password if password is None else password,
        }
        self._min = minconn or s.db_pool_min
        self._max = maxconn or s.db_pool_max
        self._timeout = s.db_pool_timeout

    def _get_pool(self):
        key = tuple(sorted(self.config.items()))
        with Database._lock:
            if key not in Database._pools:
                pool = psycopg2_pool.ThreadedConnectionPool(self._min, self._max, **self.config)
                Database._pools[key] = (pool, threading.BoundedSemaphore(self._max))
            return Database._pools[key]

    @contextmanager
    def cursor(self):
        """
        Yields (conn, cur) with dict rows; commits on success, rolls back on error.
        """
        pool, slots = self._get_pool()
        if not slots.acquire(timeout=self._timeout):
            raise TimeoutError("All database connections are busy.")
        conn = None
        try:
            conn = pool.getconn()
            try:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    yield conn, cur
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        finally:
            if conn is not None:
                pool.putconn(conn)
            slots.release()

    def connect(self):
        """
        Raw connection; give it back with release(conn), never conn.close().
        """
        return self._get_pool()[0].getconn()

    def release(self, conn):
        self._get_pool()[0].putconn(conn)

    @classmethod
    def close_all(cls):
        with cls._lock:
            for pool, _ in cls._pools.values():
                pool.closeall()
            cls._pools.clear()
