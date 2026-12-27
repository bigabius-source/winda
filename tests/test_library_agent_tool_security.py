"""Security regression tests for LibraryAgentTool upload paths."""

from unittest.mock import MagicMock, patch

import pytest

from local.tools.library_agent_tool import LibraryAgentTool


@pytest.fixture
def tool(tmp_path):
    instance = LibraryAgentTool.__new__(LibraryAgentTool)
    instance._docs = MagicMock()
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    return instance, tmp_path, uploads


@pytest.mark.parametrize(
    "filename",
    [
        "../outside.txt",
        "../../outside.txt",
        "/etc/passwd",
        r"..\\outside.txt",
        r"folder\\file.txt",
        ".",
        "..",
    ],
)
def test_add_rejects_path_components(tool, filename):
    instance, data_dir, _ = tool

    with patch("local.tools.library_agent_tool.get_data_dir", return_value=data_dir):
        result = instance._handle_add(filename, "test-correlation")

    assert "invalid filename" in result.lower()
    instance._docs.ingest_file.assert_not_called()


def test_add_rejects_symlink_outside_uploads(tool):
    instance, data_dir, uploads = tool
    outside = data_dir / "outside.txt"
    outside.write_text("private content", encoding="utf-8")
    try:
        (uploads / "linked.txt").symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is not permitted on this platform")

    with patch("local.tools.library_agent_tool.get_data_dir", return_value=data_dir):
        result = instance._handle_add("linked.txt", "test-correlation")

    assert "invalid filename" in result.lower()
    instance._docs.ingest_file.assert_not_called()
