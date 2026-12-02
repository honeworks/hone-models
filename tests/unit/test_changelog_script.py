"""scripts/changelog.sh answers what the release workflows ask of CHANGELOG.md (design/versioning.md).

Each case runs the script as a subprocess on a throwaway CHANGELOG, given through the CHANGELOG
variable, and the last two on the real one.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "changelog.sh"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

RELEASED = """# Changelog

## [Unreleased]

### Added

- Something not released yet.

## [0.2.0-rc.1] - 2026-12-03

### Fixed

- A fix in the candidate.

## [0.1.0] - 2026-12-02

### Added

- The first release.

[Unreleased]: https://example.invalid/compare/v0.2.0-rc.1...HEAD
[0.2.0-rc.1]: https://example.invalid/compare/v0.1.0...v0.2.0-rc.1
[0.1.0]: https://example.invalid/releases/tag/v0.1.0
"""


def run(*args: str, changelog: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if changelog is not None:
        env["CHANGELOG"] = str(changelog)
    return subprocess.run(
        [str(BASH), str(SCRIPT), *args], capture_output=True, text=True, env=env, cwd=ROOT, check=False
    )


@pytest.fixture
def changelog(tmp_path: Path) -> Path:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(RELEASED)
    return path


def test_latest_skips_unreleased_and_accepts_a_prerelease(changelog: Path) -> None:
    assert run("latest", changelog=changelog).stdout == "0.2.0-rc.1\n"


def test_latest_prints_nothing_before_the_first_release(tmp_path: Path) -> None:
    path = tmp_path / "CHANGELOG.md"
    path.write_text("# Changelog\n\n## [Unreleased]\n\n- Not yet.\n")
    result = run("latest", changelog=path)
    assert (result.returncode, result.stdout) == (0, "")


def test_notes_are_the_section_without_heading_and_links(changelog: Path) -> None:
    result = run("notes", "0.1.0", changelog=changelog)
    assert result.returncode == 0
    assert result.stdout == "### Added\n\n- The first release.\n"


def test_notes_stop_at_the_next_version(changelog: Path) -> None:
    notes = run("notes", "0.2.0-rc.1", changelog=changelog).stdout
    assert notes == "### Fixed\n\n- A fix in the candidate.\n"


def test_notes_for_a_missing_version_fail(changelog: Path) -> None:
    result = run("notes", "9.9.9", changelog=changelog)
    assert result.returncode == 1
    assert "no section for 9.9.9" in result.stderr


def test_notes_for_an_empty_section_fail(tmp_path: Path) -> None:
    path = tmp_path / "CHANGELOG.md"
    path.write_text("# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-12-02\n\n")
    assert run("notes", "0.1.0", changelog=path).returncode == 1


@pytest.mark.parametrize(
    ("semver", "python"),
    [
        ("0.2.0", "0.2.0"),
        ("0.2.0-rc.1", "0.2.0rc1"),
        ("1.0.0-alpha.2", "1.0.0a2"),
        ("1.0.0-beta.3", "1.0.0b3"),
    ],
)
def test_pep440_writes_a_version_as_python_does(semver: str, python: str) -> None:
    assert run("pep440", semver).stdout == f"{python}\n"


def test_the_real_changelog_and_version_file_agree() -> None:
    latest = run("latest").stdout.strip()
    if not latest:
        pytest.skip("no released version yet")
    assert run("notes", latest).returncode == 0
    init = (ROOT / "src" / "hone_models" / "__init__.py").read_text()
    match = re.search(r'^__version__ = "([^"]+)"$', init, re.M)
    assert match is not None
    assert match.group(1) == run("pep440", latest).stdout.strip()
