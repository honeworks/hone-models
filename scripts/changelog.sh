#!/usr/bin/env bash
# Reads CHANGELOG.md for the release workflows. Two questions:
#
#   scripts/changelog.sh latest         the newest released version, e.g. 0.2.0
#                                       (prints nothing if there is none yet)
#   scripts/changelog.sh notes 0.2.0    that version's section, without its
#                                       heading: the release notes
#   scripts/changelog.sh pep440 0.2.0-rc.1
#                                       the same version as Python writes it,
#                                       e.g. 0.2.0rc1 (0.2.0 stays 0.2.0)
#
# A released version is a heading such as "## [0.2.0] - 2026-12-02".
# "## [Unreleased]" is never a version. design/versioning.md explains how
# a version gets its heading.
set -euo pipefail

file="${CHANGELOG:-CHANGELOG.md}"

case "${1:-}" in
latest)
	sed -nE 's/^## \[([0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?)\].*/\1/p' "$file" | head -n 1
	;;
notes)
	version="${2:?usage: changelog.sh notes VERSION}"
	# Print the lines between this version's heading and the next one,
	# leaving out the link definitions at the end of the file and the
	# blank lines at either end of the section.
	notes=$(awk -v heading="## [$version]" '
		index($0, heading) == 1 { found = 1; next }
		found && /^## \[/ { exit }
		found && /^\[[^]]+\]: / { next }
		found { lines[++n] = $0 }
		END {
			first = 1; while (first <= n && lines[first] ~ /^[[:space:]]*$/) first++
			last = n; while (last >= first && lines[last] ~ /^[[:space:]]*$/) last--
			for (i = first; i <= last; i++) print lines[i]
		}
	' "$file")
	if [ -z "$notes" ]; then
		echo "changelog.sh: CHANGELOG.md has no section for $version" >&2
		exit 1
	fi
	printf '%s\n' "$notes"
	;;
pep440)
	version="${2:?usage: changelog.sh pep440 VERSION}"
	printf '%s\n' "$version" | sed -E 's/-alpha\.?([0-9]+)$/a\1/; s/-beta\.?([0-9]+)$/b\1/; s/-rc\.?([0-9]+)$/rc\1/'
	;;
*)
	echo "usage: changelog.sh latest | notes VERSION | pep440 VERSION" >&2
	exit 2
	;;
esac
