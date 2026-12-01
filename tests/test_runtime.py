import sys


def test_project_runs_on_the_only_supported_python_version():
    assert sys.version_info[:2] == (3, 14)
