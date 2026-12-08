"""Apply saved RDII parameters to EPA SWMM input projects."""

from pathlib import Path
import re


def _swmm_blocks(source):
    """Split INP sections while retaining their original heading and body lines."""
    parts = re.split(r"(^[ \t]*\[([^\]\r\n]+)\][^\r\n]*(?:\r\n|\n|\r|$))",
                     source, flags=re.MULTILINE)
    return [(name.strip().upper(), heading, body)
            for heading, name, body in zip(parts[1::3], parts[2::3], parts[3::3])]


def _swmm_rows(body):
    return [line.split(";", 1)[0].split() for line in body.splitlines()
            if line.split(";", 1)[0].strip()]


def apply_saved_rtk(target, saved_sections, *, group=None, rain_gage=None, node=None):
    """Apply a saved monthly RTK export to a new copy of a US-unit SWMM project.

    The returned path is beside the source project and ends in `_rtk.inp`.
    Optional group, rain-gage, and node IDs override IDs from the export.
    An existing output file raises FileExistsError.
    """
    target = Path(target).resolve()
    output = target.with_name(f"{target.stem}_rtk.inp")
    raw = target.read_bytes()
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        source = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1252"
        source = raw.decode(encoding)
    newline = "\r\n" if "\r\n" in source else "\n"

    saved = {name: _swmm_rows(body) for name, _, body in
             _swmm_blocks(Path(saved_sections).read_text(encoding="utf-8-sig"))}
    hydro = saved.get("HYDROGRAPHS", [])
    rdii = saved.get("RDII", [])
    if (len(hydro) != 37 or len(hydro[0]) != 2 or len(rdii) != 1 or len(rdii[0]) != 3
            or any(len(row) != 9 or row[0] != hydro[0][0] for row in hydro[1:])
            or rdii[0][1] != hydro[0][0]):
        raise ValueError("Choose a saved monthly swmm_rtk_sections.inp from this notebook.")
    group = hydro[0][0] if group is None else group
    rain_gage = hydro[0][1] if rain_gage is None else rain_gage
    node = rdii[0][0] if node is None else node
    if any(not name or re.search(r'[\s;\[\]"]', name) for name in (group, rain_gage, node)):
        raise ValueError("SWMM IDs must be nonempty single tokens.")

    blocks = _swmm_blocks(source)
    existing = {name: _swmm_rows(body) for name, _, body in blocks}
    flow_units = next((row[1].upper() for row in existing.get("OPTIONS", [])
                       if row[0].upper() == "FLOW_UNITS"), "CFS")
    if flow_units not in {"CFS", "GPM", "MGD"}:
        raise ValueError("This export uses US units. Choose a US-unit SWMM project.")
    if rain_gage.casefold() not in {row[0].casefold() for row in existing.get("RAINGAGES", [])}:
        raise ValueError(f"Rain gage {rain_gage!r} is missing from the project.")
    if node.casefold() not in {row[0].casefold() for section in ("JUNCTIONS", "OUTFALLS", "DIVIDERS", "STORAGE")
                               for row in existing.get(section, [])}:
        raise ValueError(f"Receiving node {node!r} is missing from the project.")

    replacements = {
        "HYDROGRAPHS": (group, [[group, rain_gage], *[[group, *row[1:]] for row in hydro[1:]]]),
        "RDII": (node, [[node, group, rdii[0][2]]]),
    }
    prefix = source.split(blocks[0][1], 1)[0]
    pieces = [prefix]
    for name, heading, body in blocks:
        if name in replacements:
            identifier, rows = replacements.pop(name)
            kept = [line for line in body.splitlines(keepends=True)
                    if (line.split(";", 1)[0].split() or [""])[0].casefold() != identifier.casefold()]
            data = newline.join(" ".join(row) for row in rows)
            body = data + newline + "".join(kept)
        pieces.append(heading.rstrip("\r\n") + newline + body if not heading.endswith(("\n", "\r")) else heading + body)
    merged = "".join(pieces)
    for name, (_, rows) in replacements.items():
        merged = merged.rstrip("\r\n") + newline * 2 + f"[{name}]" + newline
        merged += newline.join(" ".join(row) for row in rows) + newline

    with output.open("xb") as stream:
        stream.write(merged.encode(encoding))
    return output
