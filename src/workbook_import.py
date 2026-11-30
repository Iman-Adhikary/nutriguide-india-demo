"""Read the supplied NutriGuide XLSX without modifying the source workbook."""
from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree.ElementTree import iterparse, fromstring

import pandas as pd

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"main": MAIN_NS}


def _column_number(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref)
    if not letters:
        raise ValueError(f"Invalid XLSX cell reference: {cell_ref}")
    number = 0
    for char in letters.group(0):
        number = number * 26 + ord(char) - 64
    return number - 1


def _column_letters(cell_ref: str) -> str:
    return cell_ref.rstrip("0123456789")


def _cell_value(cell, shared_strings: list[str]):
    kind = cell.attrib.get("t", "n")
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.iter() if node.tag.endswith("}t")) or None
    value = cell.find("main:v", NS)
    if value is None or value.text is None:
        return None
    if kind == "s":
        return shared_strings[int(value.text)]
    if kind == "b":
        return value.text == "1"
    return value.text


def _worksheet_path(archive: zipfile.ZipFile, sheet_name: str) -> str:
    workbook = fromstring(archive.read("xl/workbook.xml"))
    relationships = fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in relationships}
    for sheet in workbook.findall(".//main:sheet", NS):
        if sheet.attrib.get("name") == sheet_name:
            target = targets[sheet.attrib[f"{{{REL_NS}}}id"]].lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"
    raise ValueError(f"Workbook sheet not found: {sheet_name}")


def read_sheet(path: str | Path, sheet_name: str) -> pd.DataFrame:
    """Read one sheet, preserving blank cells as NA and the source file unchanged."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Nutrition workbook not found: {source}")
    with zipfile.ZipFile(source) as archive:
        sheet_path = _worksheet_path(archive, sheet_name)
        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            with archive.open("xl/sharedStrings.xml") as stream:
                for _, item in iterparse(stream, events=("end",)):
                    if item.tag.endswith("}si"):
                        shared_strings.append("".join(n.text or "" for n in item.iter() if n.tag.endswith("}t")))
                        item.clear()
        rows: list[list[object]] = []
        with archive.open(sheet_path) as stream:
            for _, row in iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                cells = row.findall("main:c", NS)
                if cells:
                    values = [_cell_value(cell, shared_strings) for cell in cells]
                    max_index = max(_column_number(cell.attrib["r"]) for cell in cells)
                    row_values: list[object] = [None] * (max_index + 1)
                    for cell, value in zip(cells, values):
                        row_values[_column_number(cell.attrib["r"])] = value
                    rows.append(row_values)
                row.clear()
    if not rows:
        return pd.DataFrame()
    width = max(len(row) for row in rows)
    headers = [str(rows[0][i]).strip() if i < len(rows[0]) and rows[0][i] is not None else f"column_{i+1}" for i in range(width)]
    padded = [row + [None] * max(0, width - len(row)) for row in rows[1:]]
    frame = pd.DataFrame(padded, columns=headers)
    for column in frame.columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().sum() == frame[column].notna().sum():
            frame[column] = converted
    return frame


def iter_sheet_records(path: str | Path, sheet_name: str, columns: set[str] | None = None) -> Iterator[dict]:
    """Yield table rows from an XLSX sheet without loading the full workbook into memory."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Nutrition workbook not found: {source}")
    with zipfile.ZipFile(source) as archive:
        sheet_path = _worksheet_path(archive, sheet_name)
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            with archive.open("xl/sharedStrings.xml") as stream:
                for _, item in iterparse(stream, events=("end",)):
                    if item.tag.endswith("}si"):
                        strings.append("".join(node.text or "" for node in item.iter() if node.tag.endswith("}t")))
                        item.clear()
        header = None
        selected_by_letters = {}
        with archive.open(sheet_path) as stream:
            for _, row in iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                cells = row.findall("main:c", NS)
                if header is None:
                    header = {}
                    for cell in cells:
                        value = _cell_value(cell, strings)
                        if value is not None:
                            header[_column_number(cell.attrib["r"])] = str(value).strip()
                    selected = {name: index for index, name in header.items() if columns is None or name in columns}
                    if columns is not None:
                        missing = columns - set(selected)
                        if missing:
                            raise ValueError(f"Sheet {sheet_name} is missing columns: {', '.join(sorted(missing))}")
                    selected_by_letters = {
                        _column_letters(cell.attrib["r"]): header[_column_number(cell.attrib["r"])]
                        for cell in cells if _column_number(cell.attrib["r"]) in selected.values()
                    }
                else:
                    record = {}
                    for cell in cells:
                        name = selected_by_letters.get(_column_letters(cell.attrib["r"]))
                        if name is not None:
                            record[name] = _cell_value(cell, strings)
                    yield record
                row.clear()


def load_ifct_foods(path: str | Path) -> pd.DataFrame:
    """Load the workbook's 528 IFCT entries in their provided per-100 g basis."""
    foods = read_sheet(path, "IFCT_Foods_528")
    required = {"food_code", "food_name", "food_state", "energy_kcal", "protein_g"}
    if missing := required - set(foods.columns):
        raise ValueError("IFCT sheet is missing required columns: " + ", ".join(sorted(missing)))
    foods["food_name"] = foods["food_name"].astype("string").str.strip()
    foods = foods.dropna(subset=["food_name"])
    if foods["food_code"].duplicated().any():
        raise ValueError("IFCT sheet contains duplicate food codes")
    for column in foods.columns:
        if column not in {"food_code", "food_name", "food_group", "food_state", "diet_type", "allergens", "source"}:
            foods[column] = pd.to_numeric(foods[column], errors="coerce")
    foods["food_state"] = foods["food_state"].astype("string").str.strip()
    # IFCT's workbook explicitly says this extracted field is vitamin D2 only.
    if "vitamin_d_ug" in foods.columns and "source" in foods.columns:
        note = "vitamin_d_ug represents D2 only"
        source = foods["source"].astype("string")
        foods["source"] = source.where(source.str.contains(note, regex=False, na=False), source + "; " + note)
    return foods.reset_index(drop=True)


def workbook_sheet_names(path: str | Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        workbook = fromstring(archive.read("xl/workbook.xml"))
    return [sheet.attrib["name"] for sheet in workbook.findall(".//main:sheet", NS)]
