"""Read notebook cells and training recipes from the project README."""

import re
import shlex

from .training_logs import version_key


DRIVE_CHECKPOINTS = "/content/gdrive/MyDrive/PianoTraining/checkpoints"
TABLE_ROW = re.compile(
    r"^\| (V\d+(?:\.\d+)*|Frame)(?: ([^|\n]+?))? \| ([^|\n]+) \| `([^`\n]+)` \|[ \t]*$",
    re.MULTILINE,
)
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
CELL_LABEL = re.compile(r"^\*\*([^*\n]+)\*\*[ \t]*$", re.MULTILINE)


def _sections(markdown, level):
    parts = re.split(rf"(?m)^{'#' * level} ([^\n]+)\n", markdown)
    return dict(zip(parts[1::2], parts[2::2]))


def _plain_note(markdown):
    text = re.sub(r" ?\[[^\n\]]+\]\([^\n)]+\)", "", markdown)
    return text.replace("`", "").replace("**", "").strip()


def _notebook_cells(section):
    cells = []
    previous_end = 0
    for fence in FENCE.finditer(section):
        before = section[previous_end:fence.start()]
        previous_end = fence.end()
        language, code = fence.groups()
        if language != "python" and not (language == "bash" and code.startswith("%%bash\n")):
            continue
        labels = list(CELL_LABEL.finditer(before))
        if labels:
            heading = labels[-1]
            cells.append({"label": heading[1], "note": _plain_note(before[heading.end():]),
                          "code": code.rstrip("\n")})
    return cells


def _adapt_to_colab(command):
    args = shlex.split(command)
    if args[:4] != ["python", "-m", "piano_ml", "train"]:
        return None
    for index, option in enumerate(args[:-1]):
        value = args[index + 1]
        if option in ("--output", "--resume", "--init-from") and value.startswith("checkpoints/"):
            filename = value.removeprefix("checkpoints/")
            filename = re.sub(r"(\.last)?\.pt$", r"-colab\g<0>", filename)
            args[index + 1] = f"{DRIVE_CHECKPOINTS}/{filename}"
        elif option == "--device" and value == "auto":
            args[index + 1] = "cuda"
    return "!" + shlex.join(["python", "-u", *args[1:]])


def _table_recipes(section, *, adapted=False):
    recipes = {}
    for version, variant, label, code in TABLE_ROW.findall(section):
        if adapted:
            code = _adapt_to_colab(code)
        if not code or not code.startswith("!python "):
            continue
        recipe = recipes.setdefault(version, {"version": version, "title": version,
                                               "note": "", "adapted": adapted, "cells": []})
        recipe["cells"].append({"label": f"{label} {variant}".strip(), "note": "", "code": code})
    return recipes


def colab_catalog(readme):
    training = _sections(_sections(readme, 2).get("Training", ""), 3)
    colab = next((body for title, body in training.items()
                  if title.startswith("Google Colab training commands")), "")
    recipes = _table_recipes(training.get("Training commands", ""), adapted=True)
    colab_table = _table_recipes(colab)
    recipes.update(colab_table)

    setup = ""
    for title, body in _sections(colab, 4).items():
        if title.endswith("Colab setup"):
            setup = body
            continue
        version = title.split(" ", 1)[0]
        cells = _notebook_cells(body)
        if version_key(version) and cells:
            table_cells = colab_table.get(version, {}).get("cells", [])
            recipes[version] = {"version": version, "title": title, "adapted": False,
                                "note": _plain_note(body.strip().split("\n\n", 1)[0]),
                                "cells": cells + table_cells}

    archive = re.search(r"\((https://drive\.google\.com/file/d/[\w-]+/view[^\s)]*)\)", setup)
    return {"versions": sorted(recipes.values(), key=lambda item: version_key(item["version"]), reverse=True),
            "setup": _notebook_cells(setup), "archive_url": archive[1] if archive else None}
