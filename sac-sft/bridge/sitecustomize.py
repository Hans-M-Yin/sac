"""Inside bwrap only. Route the SDK's two HTTP endpoints to the per-run socket."""
import http.client
import socket


def connect(self):
    if self.host != "sac-broker":
        raise OSError("Only search and reader are available")
    self.sock = socket.socket(socket.AF_UNIX)
    self.sock.settimeout(self.timeout)
    self.sock.connect("/broker.sock")


http.client.HTTPConnection.connect = connect
