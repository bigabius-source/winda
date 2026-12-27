"""Tests for malformed ZeroMQ subscriber frames."""

import json
from dataclasses import asdict
from unittest.mock import patch

import zmq

from local.protocol.envelope import MessageEnvelope
from local.transport.zmq_pubsub import ZmqSubscriber


class _Socket:
    def __init__(self, frames):
        self.frames = list(frames)
        self.timeouts = []

    def connect(self, address):
        pass

    def bind(self, address):
        pass

    def setsockopt_string(self, *args):
        pass

    def setsockopt(self, option, value):
        self.timeouts.append(value)

    def recv_multipart(self):
        if self.frames:
            return self.frames.pop(0)
        raise zmq.error.Again()

    def close(self):
        pass


class _Context:
    def __init__(self, frames):
        self.sub_socket = _Socket(frames)

    def socket(self, _kind):
        return self.sub_socket

    def term(self):
        pass


def test_receive_with_timeout_skips_malformed_frames_and_returns_valid_message():
    valid = MessageEnvelope.create(
        message_type="test",
        subject="tool.result.web_search",
        sender_id="tool",
        payload={"result": "ok"},
    )
    frames = [
        [b"tool.result.web_search", b"{not-json"],
        [b"wrong.topic", json.dumps(asdict(valid)).encode("utf-8")],
        [valid.subject.encode("utf-8"), json.dumps(asdict(valid)).encode("utf-8")],
    ]
    context = _Context(frames)
    with patch("local.transport.zmq_pubsub.zmq.Context", return_value=context):
        subscriber = ZmqSubscriber("inproc://test", ["tool.result."])
        received = subscriber.receive_with_timeout(500)

    assert received is not None
    assert received.payload["result"] == "ok"
    assert len(context.sub_socket.timeouts) >= 3


def test_receive_with_timeout_returns_none_after_only_malformed_frames():
    context = _Context([[b"tool.result.x", b"[]"]])
    with patch("local.transport.zmq_pubsub.zmq.Context", return_value=context):
        subscriber = ZmqSubscriber("inproc://test", ["tool.result."])
        received = subscriber.receive_with_timeout(20)

    assert received is None
