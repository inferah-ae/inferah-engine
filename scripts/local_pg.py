"""
One call that hands back a *working* connection to a local Postgres with the deep
GMV pack already loaded: `engine, url = ensure_engine()`.

It tries the URL (default localhost:5433); if nothing is listening it boots a
throwaway cluster under `.localpg/` using local Postgres binaries (Homebrew etc.),
creates the database, applies `sql/schema.sql`, and runs the deterministic seeder.
Idempotent: re-running reuses whatever is already there. `stop_local_postgres()`
shuts the bootstrapped cluster down.

This keeps the notebook thin — all the platform plumbing lives here.
"""
from __future__ import annotations
import os
import re
import shutil
import pathlib
import subprocess

from sqlalchemy import create_engine, text

DEFAULT_URL = "postgresql+psycopg2://inferah:inferah@localhost:5433/inferah"
_PG_CANDIDATES = [
    "/opt/homebrew/opt/postgresql@16/bin",
    "/usr/local/opt/postgresql@16/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
]


def _pgbin() -> str | None:
    for c in _PG_CANDIDATES:
        if pathlib.Path(c, "pg_ctl").exists():
            return c
    found = shutil.which("pg_ctl")
    return str(pathlib.Path(found).parent) if found else None


def _parse(url: str):
    m = re.search(r"://([^:]+):([^@]+)@([^:/]+):(\d+)/(\w+)", url)
    user, pw, host, port, db = m.groups()
    return user, pw, host, int(port), db


def _connect(url: str):
    try:
        e = create_engine(url, future=True)
        with e.connect() as c:
            c.execute(text("select 1"))
        return e
    except Exception:
        return None


def _seeded(engine) -> bool:
    try:
        with engine.connect() as c:
            return (c.execute(text("select count(*) from orders_clean")).scalar() or 0) > 0
    except Exception:
        return False


def _clean_statements(sql: str):
    no_comments = "\n".join(re.sub(r"--.*$", "", line) for line in sql.splitlines())
    return [s.strip() for s in no_comments.split(";") if s.strip()]


def _start_cluster(url: str, repo_root: pathlib.Path):
    user, _pw, _host, port, _db = _parse(url)
    pgbin = _pgbin()
    if not pgbin:
        raise RuntimeError(
            f"Nothing is listening at {url} and no local Postgres binaries were found "
            "to start one. Either `docker compose up -d` or start your own server.")
    datadir = repo_root / ".localpg"
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    if not (datadir / "PG_VERSION").exists():
        datadir.mkdir(parents=True, exist_ok=True)
        subprocess.run([f"{pgbin}/initdb", "-D", str(datadir), "-U", user,
                        "--auth=trust", "--locale=C"],
                       check=True, env=env, capture_output=True)
    subprocess.run([f"{pgbin}/pg_ctl", "-D", str(datadir),
                    "-o", f"-p {port} -k /tmp", "-l", str(datadir / "server.log"),
                    "-w", "start"],
                   check=True, env=env, capture_output=True)


def _ensure_database(url: str):
    _user, _pw, _host, _port, db = _parse(url)
    admin = create_engine(url.rsplit("/", 1)[0] + "/postgres",
                          isolation_level="AUTOCOMMIT", future=True)
    with admin.connect() as c:
        if not c.execute(text("select 1 from pg_database where datname=:d"),
                         {"d": db}).scalar():
            c.execute(text(f'create database "{db}"'))
    admin.dispose()


def _apply_schema_and_seed(engine, url: str, repo_root: pathlib.Path):
    if _seeded(engine):
        return
    sql = (repo_root / "sql" / "schema.sql").read_text()
    with engine.begin() as c:
        for stmt in _clean_statements(sql):
            c.execute(text(stmt))
    user, pw, host, port, db = _parse(url)
    os.environ["INFERAH_PG_DSN"] = (
        f"host={host} port={port} dbname={db} user={user} password={pw}")
    import sys
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts import seed_postgres
    seed_postgres.main()


def ensure_engine(url: str | None = None, repo_root: str = "."):
    """Return (sqlalchemy_engine, url) for a local Postgres that has the deep pack
    loaded — bootstrapping a cluster, database, schema and seed as needed."""
    url = url or os.environ.get("INFERAH_PG_URL", DEFAULT_URL)
    root = pathlib.Path(repo_root).resolve()
    if _connect(url.rsplit("/", 1)[0] + "/postgres") is None:
        _start_cluster(url, root)
    _ensure_database(url)
    engine = create_engine(url, future=True)
    _apply_schema_and_seed(engine, url, root)
    return engine, url


def stop_local_postgres(repo_root: str = "."):
    datadir = pathlib.Path(repo_root).resolve() / ".localpg"
    pgbin = _pgbin()
    if pgbin and (datadir / "PG_VERSION").exists():
        subprocess.run([f"{pgbin}/pg_ctl", "-D", str(datadir), "stop", "-m", "fast"],
                       env={**os.environ, "LC_ALL": "C"}, capture_output=True)


if __name__ == "__main__":
    eng, u = ensure_engine()
    with eng.connect() as c:
        n = c.execute(text("select count(*) from gmv_deep_base")).scalar()
    print(f"ready: {u}  ({n:,} rows in gmv_deep_base)")
