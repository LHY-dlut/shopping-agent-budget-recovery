"""Real socket lifecycle tests for the deployed service manager; stdlib only."""
import argparse
import importlib.util
import os
from pathlib import Path
import socket
import unittest

CONTROL = None


class PortLifecycleTest(unittest.TestCase):
    def test_active_listener_stays_busy(self):
        for host in ("127.0.0.1", "0.0.0.0"):
            with self.subTest(host=host), socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((host, 0))
                listener.listen()
                self.assertFalse(CONTROL.port_free("127.0.0.1", listener.getsockname()[1]))

    @unittest.skipIf(os.name == "nt", "Linux HTTP TIME_WAIT semantics")
    def test_completed_connection_allows_server_restart(self):
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port), timeout=2)
        connection, _ = listener.accept()
        connection.shutdown(socket.SHUT_WR)
        self.assertEqual(client.recv(1), b"")
        client.close()
        self.assertEqual(connection.recv(1), b"")
        connection.close()
        listener.close()
        self.assertTrue(CONTROL.port_free("127.0.0.1", port))
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", port))
            server.listen()
            self.assertFalse(CONTROL.port_free("127.0.0.1", port))

    def test_unused_port_is_available(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.assertTrue(CONTROL.port_free("127.0.0.1", port))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    args, remaining = p.parse_known_args()
    spec = importlib.util.spec_from_file_location("tested_service_control", args.project / "scripts/service_control.py")
    CONTROL = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CONTROL)
    unittest.main(argv=[__file__, *remaining], verbosity=2)
