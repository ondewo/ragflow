"""Recovery of RetryingPooledPostgresqlDatabase from connections that a leader change or a proxy closed."""

import socket

from peewee import InterfaceError, OperationalError
from playhouse.pool import PooledPostgresqlDatabase
from psycopg2.extensions import TRANSACTION_STATUS_IDLE

import api.db.db_models as db_models
from api.db.db_models import POSTGRES_CONNECTION_DEFAULTS, RetryingPooledPostgresqlDatabase


class IdleConnection:
    """An idle psycopg2 connection on one end of a socket pair."""

    def __init__(self, sock=None):
        self.sock = sock
        self.closed = 0

    def fileno(self):
        return self.sock.fileno()

    def get_transaction_status(self):
        return TRANSACTION_STATUS_IDLE

    def close(self):
        self.closed = 1


def test_connections_get_a_connect_timeout_and_keepalives_unless_configured():
    db = RetryingPooledPostgresqlDatabase("ragflow", connect_timeout=2, sslmode="verify-full")

    assert db.connect_params == {**POSTGRES_CONNECTION_DEFAULTS, "connect_timeout": 2, "sslmode": "verify-full"}


def test_an_idle_connection_that_the_server_closed_is_not_handed_out():
    db = RetryingPooledPostgresqlDatabase("ragflow")
    ours, theirs = socket.socketpair()
    connection = IdleConnection(ours)
    try:
        assert not db._is_closed(connection)
        theirs.close()
        assert db._is_closed(connection)
    finally:
        ours.close()


def test_an_idle_connection_with_unread_data_is_not_handed_out():
    db = RetryingPooledPostgresqlDatabase("ragflow")
    ours, theirs = socket.socketpair()
    try:
        theirs.sendall(b"E")
        assert db._is_closed(IdleConnection(ours))
    finally:
        ours.close()
        theirs.close()


def test_a_lost_connection_drops_the_idle_connections_too(monkeypatch):
    db = RetryingPooledPostgresqlDatabase("ragflow")
    idle = [IdleConnection(), IdleConnection()]
    db._connections = [(0, object(), connection) for connection in idle]
    monkeypatch.setattr(db, "connect", lambda: None)

    db._handle_connection_loss()

    assert all(connection.closed for connection in idle)
    assert db._connections == []


def test_retries_after_a_lost_connection_wait_at_most_a_second(monkeypatch):
    db = RetryingPooledPostgresqlDatabase("ragflow", max_retries=4, retry_delay=1)
    calls = []
    sleeps = []

    def execute(_self, sql, params=None, commit=True):
        calls.append(sql)
        if len(calls) <= 4:
            raise OperationalError("SSL connection has been closed unexpectedly")
        return "cursor"

    monkeypatch.setattr(PooledPostgresqlDatabase, "execute_sql", execute)
    monkeypatch.setattr(db, "in_transaction", lambda: False)
    monkeypatch.setattr(db, "_handle_connection_loss", lambda: None)
    monkeypatch.setattr(db_models.time, "sleep", sleeps.append)

    assert db.execute_sql("SELECT 1") == "cursor"
    assert sleeps == [1, 1, 1, 1]


def test_a_connection_that_another_thread_closed_is_replaced_without_a_retry(monkeypatch):
    db = RetryingPooledPostgresqlDatabase("ragflow")
    closed = IdleConnection()
    closed.closed = 1
    db._state.conn = closed
    db._state.closed = False
    seen = []
    sleeps = []

    def execute(self, sql, params=None, commit=True):
        seen.append(self._state.conn)
        if self._state.conn is closed:
            raise InterfaceError("connection already closed")
        return "cursor"

    monkeypatch.setattr(PooledPostgresqlDatabase, "execute_sql", execute)
    monkeypatch.setattr(db_models.time, "sleep", sleeps.append)

    assert db.execute_sql("SELECT 1") == "cursor"
    assert seen == [None]
    assert sleeps == []
