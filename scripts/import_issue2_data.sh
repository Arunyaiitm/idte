#!/usr/bin/env bash
set -Eeuo pipefail

source_archive="${1:-/app/tmp/data_ncb-20261017T110212Z-1-001.zip}"
import_root="${2:-/app/data/imports/issue_2}"
archive_dir="${import_root}/source"
extract_dir="${import_root}/extracted"
archive_name="$(basename "${source_archive}")"
archive_copy="${archive_dir}/${archive_name}"
checksum_file="${archive_copy}.sha256"
bulletin_root="${extract_dir}/data_ncb/processed/ncb_bulletins"

if [[ ! -f "${source_archive}" ]]; then
    printf 'Error: source archive not found: %s\n' "${source_archive}" >&2
    exit 1
fi

for command_name in python unzip sha256sum cmp; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        printf 'Error: required command is unavailable: %s\n' "${command_name}" >&2
        exit 1
    fi
done

python - "${source_archive}" <<'PY'
import sys
import zipfile
from pathlib import PurePosixPath

archive_path = sys.argv[1]
with zipfile.ZipFile(archive_path) as archive:
    unsafe = []
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            unsafe.append(name)
    if unsafe:
        raise SystemExit(f"Error: unsafe archive paths detected: {unsafe[:5]}")
PY

unzip -tq "${source_archive}" >/dev/null
mkdir -p "${archive_dir}" "${extract_dir}"

if [[ -f "${archive_copy}" ]]; then
    if ! cmp -s "${source_archive}" "${archive_copy}"; then
        printf 'Error: destination archive exists with different content: %s\n' "${archive_copy}" >&2
        exit 1
    fi
else
    cp --preserve=timestamps "${source_archive}" "${archive_copy}"
fi

checksum="$(sha256sum "${archive_copy}" | awk '{print $1}')"
printf '%s  %s\n' "${checksum}" "${archive_name}" > "${checksum_file}"

unzip -q -o "${archive_copy}" -d "${extract_dir}"

manifest="${bulletin_root}/manifest.csv"
jsonl="${bulletin_root}/bulletins.jsonl"
text_dir="${bulletin_root}/text"

if [[ ! -f "${manifest}" || ! -f "${jsonl}" || ! -d "${text_dir}" ]]; then
    printf 'Error: expected Issue #2 outputs were not found after extraction.\n' >&2
    exit 1
fi

manifest_rows="$(awk 'END {print (NR > 0 ? NR - 1 : 0)}' "${manifest}")"
jsonl_rows="$(wc -l < "${jsonl}" | tr -d '[:space:]')"
text_files="$(find "${text_dir}" -maxdepth 1 -type f -name '*.txt' -printf '.' | wc -c | tr -d '[:space:]')"

if [[ "${manifest_rows}" != "79" || "${jsonl_rows}" != "5558" || "${text_files}" != "79" ]]; then
    printf 'Error: validation counts differ from the reviewed Issue #2 package.\n' >&2
    printf 'Manifest rows: %s; JSONL rows: %s; text files: %s\n' \
        "${manifest_rows}" "${jsonl_rows}" "${text_files}" >&2
    exit 1
fi

printf 'Issue #2 data import complete\n'
printf 'Archive: %s\n' "${archive_copy}"
printf 'SHA-256: %s\n' "${checksum}"
printf 'Extracted data: %s\n' "${bulletin_root}"
printf 'Bulletins: %s\n' "${manifest_rows}"
printf 'Pages: %s\n' "${jsonl_rows}"
printf 'Text files: %s\n' "${text_files}"
