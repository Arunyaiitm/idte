#!/usr/bin/env python3
"""Inspect the structured seizure spreadsheet inside the collaboration zip.

The script summarizes workbook structure and column-level properties without
dumping unnecessary personally identifying values.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_ZIP = Path("/app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip")
DEFAULT_TEXT_OUTPUT = Path("/app/data/processed/seizure_excel_summary.txt")
DEFAULT_JSON_OUTPUT = Path("/app/data/processed/seizure_excel_summary.json")

PII_PATTERNS = re.compile(
    r"(name|phone|mobile|email|aadhaar|aadhar|passport|license|licence|address|"
    r"contact|father|mother|accused|suspect|person|vehicle|registration|fir)",
    re.IGNORECASE,
)
DATE_NAME_RE = re.compile(r"(date|time|year|month|day)", re.IGNORECASE)


def find_excel(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    candidates = []
    for info in archive.infolist():
        normalized = info.filename.replace("\\", "/")
        if info.is_dir():
            continue
        if normalized.lower().endswith(".xlsx") and "/data_undoc_drug_seizures/" in f"/{normalized}":
            candidates.append(info)
    if not candidates:
        raise FileNotFoundError("No .xlsx file found under data_undoc_drug_seizures/ in the collaboration zip")
    return sorted(candidates, key=lambda item: item.filename.lower())[0]


def to_jsonable(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (int, float, str, bool)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    return str(value)


def is_potential_pii(column: str) -> bool:
    return bool(PII_PATTERNS.search(str(column)))


def sanitize_value(column: str, value: Any) -> Any:
    if pd.isna(value):
        return None
    if is_potential_pii(column):
        text = str(value)
        if not text.strip():
            return None
        return f"[redacted {len(text)} chars]"
    return to_jsonable(value)


def infer_date_summary(series: pd.Series, column: str) -> dict[str, Any] | None:
    if not DATE_NAME_RE.search(str(column)) and not pd.api.types.is_datetime64_any_dtype(series):
        return None
    parsed = pd.to_datetime(series, errors="coerce")
    valid = parsed.dropna()
    if valid.empty:
        return None
    return {
        "parseable_values": int(valid.shape[0]),
        "min": valid.min().isoformat(),
        "max": valid.max().isoformat(),
    }


def numeric_summary(series: pd.Series) -> dict[str, Any] | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return None
    return {
        "count": int(numeric.shape[0]),
        "min": to_jsonable(numeric.min()),
        "max": to_jsonable(numeric.max()),
        "median": to_jsonable(numeric.median()),
    }


def top_values(series: pd.Series, column: str, limit: int = 10) -> list[dict[str, Any]]:
    counts = series.dropna().astype(str).map(str.strip)
    counts = counts[counts != ""].value_counts().head(limit)
    values = []
    for value, count in counts.items():
        display_value = f"[redacted {len(value)} chars]" if is_potential_pii(column) else value
        values.append({"value": display_value, "count": int(count)})
    return values


def sample_rows(df: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
    rows = []
    if df.empty:
        return rows
    sample = df.head(limit)
    for _, row in sample.iterrows():
        rows.append({str(column): sanitize_value(str(column), row[column]) for column in df.columns})
    return rows


def formatting_warnings(df: pd.DataFrame) -> list[str]:
    warnings = []
    columns = [str(column) for column in df.columns]
    stripped = [column.strip() for column in columns]
    if columns != stripped:
        warnings.append("Some column names have leading or trailing whitespace.")
    lowered = [column.lower() for column in stripped]
    duplicates = sorted({column for column in lowered if lowered.count(column) > 1})
    if duplicates:
        warnings.append(f"Duplicate or case-insensitive duplicate column names detected: {duplicates}")
    unnamed = [column for column in columns if column.lower().startswith("unnamed")]
    if unnamed:
        warnings.append(f"Unnamed spreadsheet columns detected: {unnamed}")
    for column in df.columns:
        if df[column].dtype == object:
            text = df[column].dropna().astype(str)
            if not text.empty and (text != text.str.strip()).any():
                warnings.append(f"Column '{column}' contains values with leading or trailing whitespace.")
    return warnings


def useful_columns(df: pd.DataFrame) -> list[str]:
    keywords = re.compile(
        r"(date|state|district|city|location|drug|substance|quantity|weight|value|"
        r"agency|source|case|section|category|country|route|seizure)",
        re.IGNORECASE,
    )
    return [str(column) for column in df.columns if keywords.search(str(column))]


def summarize_sheet(name: str, df: pd.DataFrame) -> dict[str, Any]:
    row_count, column_count = df.shape
    missing = {}
    unique_counts = {}
    inferred_types = {}
    date_ranges = {}
    numeric_ranges = {}
    categorical_top_values = {}
    pii_columns = []

    for column in df.columns:
        column_name = str(column)
        series = df[column]
        missing_count = int(series.isna().sum())
        missing[column_name] = {
            "count": missing_count,
            "percent": round((missing_count / row_count * 100), 2) if row_count else 0.0,
        }
        unique_counts[column_name] = int(series.nunique(dropna=True))
        inferred_types[column_name] = str(series.dtype)
        if is_potential_pii(column_name):
            pii_columns.append(column_name)

        date_summary = infer_date_summary(series, column_name)
        if date_summary:
            date_ranges[column_name] = date_summary

        number_summary = numeric_summary(series)
        if number_summary and (pd.api.types.is_numeric_dtype(series) or unique_counts[column_name] > 0):
            numeric_ranges[column_name] = number_summary

        if unique_counts[column_name] <= 50 or series.dtype == object:
            categorical_top_values[column_name] = top_values(series, column_name)

    return {
        "sheet_name": name,
        "rows": int(row_count),
        "columns": int(column_count),
        "column_names": [str(column) for column in df.columns],
        "inferred_data_types": inferred_types,
        "missing_values": missing,
        "unique_values": unique_counts,
        "date_ranges": date_ranges,
        "numeric_summaries": numeric_ranges,
        "top_value_counts": categorical_top_values,
        "duplicate_rows": int(df.duplicated().sum()) if row_count else 0,
        "sample_rows": sample_rows(df),
        "formatting_warnings": formatting_warnings(df),
        "potential_pii_columns": pii_columns,
        "potential_research_columns": useful_columns(df),
    }


def build_text_report(excel_path: str, summary: dict[str, Any]) -> str:
    lines = [
        "# Seizure Excel Summary",
        "",
        f"- Source workbook: `{excel_path}`",
        f"- Sheet count: {len(summary['sheets'])}",
        f"- Sheets: {', '.join(summary['sheet_names'])}",
        "",
    ]

    for sheet in summary["sheets"]:
        lines.extend(
            [
                f"## Sheet: {sheet['sheet_name']}",
                "",
                f"- Dimensions: {sheet['rows']} rows x {sheet['columns']} columns",
                f"- Duplicate rows: {sheet['duplicate_rows']}",
                f"- Columns: {', '.join(sheet['column_names'])}",
                f"- Potential PII columns: {', '.join(sheet['potential_pii_columns']) if sheet['potential_pii_columns'] else 'None detected'}",
                f"- Potential research columns: {', '.join(sheet['potential_research_columns']) if sheet['potential_research_columns'] else 'None detected'}",
                "",
                "### Inferred Data Types",
            ]
        )
        for column, dtype in sheet["inferred_data_types"].items():
            lines.append(f"- `{column}`: {dtype}")

        lines.extend(["", "### Missing Values"])
        for column, values in sheet["missing_values"].items():
            lines.append(f"- `{column}`: {values['count']} ({values['percent']}%)")

        lines.extend(["", "### Unique Values"])
        for column, count in sheet["unique_values"].items():
            lines.append(f"- `{column}`: {count}")

        lines.extend(["", "### Date Ranges"])
        if sheet["date_ranges"]:
            for column, values in sheet["date_ranges"].items():
                lines.append(f"- `{column}`: {values['min']} to {values['max']} ({values['parseable_values']} parseable)")
        else:
            lines.append("- None detected")

        lines.extend(["", "### Numeric Summaries"])
        if sheet["numeric_summaries"]:
            for column, values in sheet["numeric_summaries"].items():
                lines.append(
                    f"- `{column}`: min={values['min']}, max={values['max']}, "
                    f"median={values['median']}, count={values['count']}"
                )
        else:
            lines.append("- None detected")

        lines.extend(["", "### Top Value Counts"])
        for column, values in sheet["top_value_counts"].items():
            compact = "; ".join(f"{item['value']} ({item['count']})" for item in values[:10])
            lines.append(f"- `{column}`: {compact if compact else 'No non-empty values'}")

        lines.extend(["", "### Formatting Warnings"])
        if sheet["formatting_warnings"]:
            for warning in sheet["formatting_warnings"]:
                lines.append(f"- {warning}")
        else:
            lines.append("- None detected")

        lines.extend(["", "### Representative Sample Rows"])
        if sheet["sample_rows"]:
            for index, row in enumerate(sheet["sample_rows"], start=1):
                lines.append(f"- Row {index}: {json.dumps(row, ensure_ascii=False)}")
        else:
            lines.append("- No rows")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", default=str(DEFAULT_ZIP))
    parser.add_argument("--text-output", default=str(DEFAULT_TEXT_OUTPUT))
    parser.add_argument("--json-output", default=str(DEFAULT_JSON_OUTPUT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    zip_path = Path(args.zip_path)
    text_output = Path(args.text_output)
    json_output = Path(args.json_output)

    if not zip_path.exists():
        raise FileNotFoundError(f"Collaboration zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as archive:
        excel_info = find_excel(archive)
        workbook_bytes = archive.read(excel_info)

    workbook = pd.ExcelFile(io.BytesIO(workbook_bytes), engine="openpyxl")
    summary = {
        "source_workbook": excel_info.filename,
        "sheet_names": workbook.sheet_names,
        "sheets": [],
    }

    for sheet_name in workbook.sheet_names:
        df = workbook.parse(sheet_name=sheet_name)
        summary["sheets"].append(summarize_sheet(sheet_name, df))

    text_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    text_output.write_text(build_text_report(excel_info.filename, summary), encoding="utf-8")

    print(f"Workbook: {excel_info.filename}")
    print(f"Sheets inspected: {len(workbook.sheet_names)}")
    print(f"Text summary: {text_output}")
    print(f"JSON summary: {json_output}")


if __name__ == "__main__":
    main()
