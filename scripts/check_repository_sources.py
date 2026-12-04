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


def missing_manifest_paths(manifest):
    # Manifests use plain paths in YAML values and shell commands.
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        for token in MANIFEST_TOKEN.findall(line.partition("#")[0]):
            path = Path(token)
            if path.is_absolute():
                continue
            if path.suffix in {".py", ".sh", ".qmd", ".yaml", ".yml", ".css"} or "tests" in path.parts:
                if not (path.exists() or (manifest.parent / path).exists()):
                    yield f"{manifest}:{number}: {path}"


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
          f"Script, test and notebook paths passed in {len(manifests)} study manifests.")


if __name__ == "__main__":
    main()
