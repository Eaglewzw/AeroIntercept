"""Startup retries are bounded and never conceal protocol or permission errors."""
from unittest.mock import MagicMock

import pytest

from aerointercept.gazebo import client as client_module
from aerointercept.gazebo.client import GazeboBridgeClient
from aerointercept.gazebo.protocol import BridgeProtocolError


@pytest.fixture
def transport(monkeypatch):
    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(client_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(client_module.time, "sleep", sleep)
    connections = []

    def socket(*args):
        connection = MagicMock()
        connections.append(connection)
        return connection

    factory = MagicMock(side_effect=socket)
    monkeypatch.setattr(client_module.socket, "socket", factory)
    return factory, connections, sleeps


@pytest.mark.parametrize("error", [FileNotFoundError(), ConnectionRefusedError()])
def test_retries_only_startup_connection_failures(transport, monkeypatch, error):
    factory, connections, sleeps = transport
    first = factory()
    first.connect.side_effect = error
    second = factory()
    factory.side_effect = [first, second]
    client = GazeboBridgeClient("test.sock", timeout=10.)
    monkeypatch.setattr(client, "ping", lambda: {"ready": True})

    assert client.connect(wait_seconds=1.) == {"ready": True}
    first.close.assert_called_once()
    second.close.assert_not_called()
    assert client.connected
    assert sleeps == [.1]
    assert second.settimeout.call_args.args == (10.,)
    assert all(call.args[0] <= 1. for call in second.settimeout.call_args_list[:-1])
    client.close()
    client.close()
    second.close.assert_called_once()
    assert not client.connected


def test_permission_error_is_not_retried(transport):
    factory, connections, sleeps = transport
    connection = factory()
    error = PermissionError("socket access denied")
    connection.connect.side_effect = error
    factory.side_effect = [connection]
    client = GazeboBridgeClient("test.sock")
    with pytest.raises(PermissionError) as caught:
        client.connect()
    assert caught.value is error
    assert sleeps == []
    connection.close.assert_called_once()
    assert not client.connected


@pytest.mark.parametrize("error", [
    BridgeProtocolError("bad version"), TimeoutError("ping timed out"),
    EOFError("bridge closed"), KeyboardInterrupt(),
])
def test_failed_handshake_releases_socket_without_retry(transport, monkeypatch, error):
    factory, connections, sleeps = transport
    client = GazeboBridgeClient("test.sock")
    monkeypatch.setattr(client, "ping", MagicMock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        client.connect()
    assert caught.value is error
    assert factory.call_count == 1
    assert sleeps == []
    connections[0].close.assert_called_once()
    assert not client.connected


def test_readiness_timeout_remains_distinct_from_missing_socket(transport, monkeypatch):
    factory, connections, sleeps = transport
    client = GazeboBridgeClient("test.sock")
    monkeypatch.setattr(client, "ping", lambda: {"ready": False})
    with pytest.raises(TimeoutError, match="did not become ready"):
        client.connect(wait_seconds=.3)
    assert sum(sleeps) == pytest.approx(.3)
    assert factory.call_count == 1
    connections[0].close.assert_called_once()
    assert not client.connected


def test_connection_deadline_preserves_original_cause(transport):
    factory, connections, sleeps = transport
    error = FileNotFoundError("not started")
    create_socket = factory.side_effect

    def missing_socket(*args):
        connection = create_socket(*args)
        connection.connect.side_effect = error
        return connection

    factory.side_effect = missing_socket
    client = GazeboBridgeClient("test.sock")
    with pytest.raises(ConnectionError, match="test.sock") as caught:
        client.connect(wait_seconds=.15)
    assert caught.value.__cause__ is error
    assert sum(sleeps) == pytest.approx(.15)
    assert len(connections) == 2
    for connection in connections:
        connection.close.assert_called_once()
    assert not client.connected


@pytest.mark.parametrize("wait", [0., -1., float("nan"), float("inf")])
def test_invalid_wait_does_not_create_socket(transport, wait):
    factory, _, _ = transport
    with pytest.raises(ValueError, match="wait_seconds"):
        GazeboBridgeClient("test.sock").connect(wait_seconds=wait)
    factory.assert_not_called()
