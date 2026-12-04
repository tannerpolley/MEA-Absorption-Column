"""Check maintained docs and Python source without executing study scripts."""
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit


FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,}).*$")
LINK = re.compile(r"\[[^\]\n]*\]\(\s*(?:<([^>]+)>|((?:[^()\s]|\([^()]*\))*))")
MANIFEST_TOKEN = re.compile(r"[\w./-]+")
REFERENCE = re.compile(r"^ {0,3}\[[^\]\n]+\]:\s*(?:<([^>]+)>|(\S+))")


def local_targets(text):
    fence = None
    for line in text.splitlines():
        delimiter = FENCE.match(line)
        if delimiter:
            mark = delimiter[1]
            if fence is None:
                fence = mark
            elif mark.startswith(fence) and not line.strip().strip(fence[0]).strip():
                fence = None
        elif fence is None:
            line = re.sub(r"(`+).*?\1", "", line)
            for target in [*LINK.finditer(line), *REFERENCE.finditer(line)]:
                destination = urlsplit(target[1] or target[2])
                if destination.path and not (destination.scheme or destination.netloc):
                    path = Path(unquote(destination.path))
                    if not path.is_absolute():
                        yield path


COMMAND_SUFFIXES = {".py", ".sh", ".qmd", ".yaml", ".yml", ".toml", ".json", ".csv", ".md", ".pdf", ".css"}


def _path_exists(manifest, token):
    path = Path(token)
    if path.is_absolute() or "*" in token:
        return True
    return path.exists() or (manifest.parent / path).exists()


def missing_manifest_paths(manifest):
    # Check declared input/output/tracked-result/dataset paths and command file/test paths.
    lines = manifest.read_text(encoding="utf-8").splitlines()
    section, subsection = None, None
    item, item_indent, item_section, item_subsection = None, None, None, None

    def flush_item():
        if not item:
            return
        if "path" in item:
            line_no, val = item["path"]
            kind = item.get("kind", (0, ""))[1]
            if not (item_section == "outputs" and kind.startswith("future_")) and not _path_exists(manifest, val):
                yield f"{manifest}:{line_no}: {val}"
        if "script" in item:
            line_no, val = item["script"]
            if not _path_exists(manifest, val):
                yield f"{manifest}:{line_no}: {val}"
        if "scalar" in item and (
            item_section in {"inputs", "tracked_results"}
            or (item_section == "historical_outputs" and item_subsection == "paths")
            or (item_section == "external_dependencies" and item_subsection == "repo_owned_datasets")
        ):
            line_no, val = item["scalar"]
            if not _path_exists(manifest, val):
                yield f"{manifest}:{line_no}: {val}"

    for index, raw in enumerate(lines):
        number = index + 1
        code = raw.partition("#")[0].rstrip()
        if not code.strip():
            continue
        indent = len(code) - len(code.lstrip(" "))
        stripped = code.strip()

        if item is not None and (indent < item_indent or (indent == item_indent and stripped.startswith("- "))):
            yield from flush_item()
            item = None

        if indent == 0 and ":" in stripped:
            section, subsection = stripped.split(":", 1)[0], None
            continue
        if indent in {2, 4} and ":" in stripped and not stripped.startswith("- "):
            if item is None or indent <= item_indent:
                subsection = stripped.split(":", 1)[0]

        if stripped.startswith("- "):
            rest = stripped[2:].strip()
            item, item_indent, item_section, item_subsection = {}, indent, section, subsection
            if ":" in rest and section != "commands":
                key, val = rest.split(":", 1)
                item[key.strip()] = (number, val.strip().strip("'\""))
            elif section != "commands":
                item["scalar"] = (number, rest.strip("'\""))
        elif item is not None and indent > item_indent and ":" in stripped:
            key, val = stripped.split(":", 1)
            item[key.strip()] = (number, val.strip().strip("'\""))

        if section == "commands":
            tokens = MANIFEST_TOKEN.findall(code)
            for pos, token in enumerate(tokens):
                if pos > 0 and tokens[pos - 1] in {"--output", "--output-dir"}:
                    continue
                path = Path(token)
                if not path.is_absolute() and (path.suffix in COMMAND_SUFFIXES or "tests" in path.parts):
                    if not _path_exists(manifest, token):
                        yield f"{manifest}:{number}: {path}"

    yield from flush_item()


def main():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src", "tests", "scripts", "analyses", "docs/scientific"],
    ).decode().split("\0")
    scripts = [
        Path(path) for path in tracked
        if path.endswith(".py") and "/results/" not in path and Path(path).is_file()
    ]
    for path in scripts:
        compile(path.read_bytes(), str(path), "exec")
    docs = [
        Path("README.md"), Path("AGENTS.md"), Path("analyses/README.md"),
        *sorted(Path("docs/scientific").glob("*.md")),
        *sorted(Path("analyses").glob("*/README.md")),
    ]
    failures = [
        f"{doc}: {target}" for doc in docs
        for target in local_targets(doc.read_text(encoding="utf-8"))
        if not (doc.parent / target).exists()
    ]
    manifests = sorted(Path("analyses").glob("*/analysis.yaml"))
    failures.extend(missing for manifest in manifests for missing in missing_manifest_paths(manifest))
    if failures:
        raise SystemExit("Unresolved local documentation or manifest paths:\n" + "\n".join(failures))
    print(f"Python syntax passed for {len(scripts)} files. Relative links passed in {len(docs)} documents. "
          f"Manifest input, output, result, script, test and notebook paths passed in {len(manifests)} study manifests.")


if __name__ == "__main__":
    main()
