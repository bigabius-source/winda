"""Thread-safety tests for the ZeroMQ publisher wrapper."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from local.protocol.envelope import MessageEnvelope
from local.transport.zmq_pubsub import ZmqPublisher


class _Socket:
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.sent = []

    def connect(self, address):
        pass

    def bind(self, address):
        pass

    def send_multipart(self, payload):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.005)
        self.sent.append(payload)
        with self.lock:
            self.active -= 1

    def close(self):
        pass


class _Context:
    def __init__(self):
        self.pub_socket = _Socket()

    def socket(self, _kind):
        return self.pub_socket

    def term(self):
        pass


def test_publisher_serializes_concurrent_sends():
    context = _Context()
    with patch("local.transport.zmq_pubsub.zmq.Context", return_value=context):
        publisher = ZmqPublisher("inproc://test", bind=False)
        messages = [
            MessageEnvelope.create(
                message_type="test",
                subject="test.event",
                sender_id="test",
                payload={"index": index},
            )
            for index in range(12)
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(publisher.publish, messages))

    assert len(context.pub_socket.sent) == len(messages)
    assert context.pub_socket.max_active == 1
