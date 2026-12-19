"""
gold.connection – MySQL connectivity for the PolicyFlow Gold layer.

Reads all credentials from environment variables (never from source code).
Supports both a raw PyMySQL connection and a SQLAlchemy engine (the latter
is handy for pandas.DataFrame.to_sql round-trips).

Required environment variables
-------------------------------
GOLD_DB_HOST     MySQL server hostname or IP  (default: localhost)
GOLD_DB_PORT     MySQL port                   (default: 3306)
GOLD_DB_USER     MySQL username
GOLD_DB_PASSWORD MySQL password
GOLD_DB_NAME     Database / schema name       (default: policyflow_gold)

Optional
--------
GOLD_DB_CONNECT_TIMEOUT   TCP connect timeout in seconds (default: 10)
"""

from __future__ import annotations

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _cfg(key: str, default: str | None = None) -> str:
    """Return an env var value or the default; raise if neither is set."""
    value = os.environ.get(key, default)
    if value is None:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "Copy .env.example to .env, fill in your credentials, and "
            "load it before running the pipeline (e.g. python-dotenv or "
            "source .env on Linux/macOS, or $env:... on PowerShell)."
        )
    return value


def _connection_kwargs() -> dict:
    """Build the keyword-argument dict for PyMySQL / SQLAlchemy."""
    return {
        "host": _cfg("GOLD_DB_HOST", "localhost"),
        "port": int(_cfg("GOLD_DB_PORT", "3306")),
        "user": _cfg("GOLD_DB_USER"),
        "password": _cfg("GOLD_DB_PASSWORD"),
        "database": _cfg("GOLD_DB_NAME", "policyflow_gold"),
        "connect_timeout": int(_cfg("GOLD_DB_CONNECT_TIMEOUT", "10")),
    }


def get_connection(autocommit: bool = False):
    """
    Return a live PyMySQL connection.

    The caller is responsible for closing the connection (or use it as a
    context manager).  ``autocommit=False`` is the safe default; callers
    that handle transactions manually should leave it off.

    Raises
    ------
    EnvironmentError
        When a required env var is missing.
    pymysql.err.OperationalError
        When the MySQL server is unreachable or credentials are wrong.
    """
    try:
        import pymysql  # type: ignore[import]
        import pymysql.cursors  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "pymysql is required for the Gold layer. "
            "Install it with: pip install pymysql"
        ) from exc

    kwargs = _connection_kwargs()
    conn = pymysql.connect(
        host=kwargs["host"],
        port=kwargs["port"],
        user=kwargs["user"],
        password=kwargs["password"],
        database=kwargs["database"],
        connect_timeout=kwargs["connect_timeout"],
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=autocommit,
    )
    logger.debug(
        "Gold DB connection opened: %s@%s:%s/%s",
        kwargs["user"],
        kwargs["host"],
        kwargs["port"],
        kwargs["database"],
    )
    return conn


def get_engine(echo: bool = False):
    """
    Return a SQLAlchemy engine for the Gold MySQL database.

    Useful for ``pd.DataFrame.to_sql()`` and inspection/migration tasks.
    Requires ``sqlalchemy`` and ``pymysql`` to be installed.

    Parameters
    ----------
    echo : bool
        When True, SQLAlchemy will log every SQL statement emitted.
    """
    try:
        from sqlalchemy import create_engine  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "sqlalchemy is required to use get_engine(). "
            "Install it with: pip install sqlalchemy"
        ) from exc

    kwargs = _connection_kwargs()
    # URL format: mysql+pymysql://user:password@host:port/database
    # We build it without f-strings to avoid leaking passwords in log output.
    from urllib.parse import quote_plus
    url = (
        f"mysql+pymysql://{quote_plus(kwargs['user'])}"
        f":{quote_plus(kwargs['password'])}"
        f"@{kwargs['host']}:{kwargs['port']}"
        f"/{kwargs['database']}?charset=utf8mb4"
    )
    engine = create_engine(url, echo=echo, pool_pre_ping=True)
    logger.debug(
        "SQLAlchemy engine created for %s:%s/%s",
        kwargs["host"],
        kwargs["port"],
        kwargs["database"],
    )
    return engine


def test_connection() -> dict:
    """
    Open a connection, run a trivial query, and return diagnostic info.

    Returns a dict with keys: connected (bool), server_version (str),
    database (str), error (str).  Never raises; errors land in 'error'.
    """
    result = {
        "connected": False,
        "server_version": "",
        "database": _cfg("GOLD_DB_NAME", "policyflow_gold"),
        "error": "",
    }
    try:
        conn = get_connection(autocommit=True)
        with conn.cursor() as cur:
            cur.execute("SELECT VERSION() AS v")
            row = cur.fetchone()
            result["server_version"] = row["v"] if row else ""
        conn.close()
        result["connected"] = True
        logger.info("Gold DB connection test passed (MySQL %s)", result["server_version"])
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        logger.warning("Gold DB connection test failed: %s", exc)
    return result
