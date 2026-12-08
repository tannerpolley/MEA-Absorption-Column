#!/usr/bin/env bash
# Fetch the contract-pinned Engine wheel (if missing) and sync the uv environment.
# Safe to rerun; a fresh checkout or worktree needs only this command.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

read -r tag commit name sha < <(python3 -c '
import json; i = json.load(open("integration/epcsaft_contract.json"))["final_identity"]
print(i["release_tag"], i["engine_commit"], i["wheel_filename"], i["wheel_sha256"])')
dir="build/engine-wheels/$tag"
wheel="$dir/$name"

check_wheel_hash() {
  echo "$sha  $1" | sha256sum --check --strict --quiet || { echo "wheel hash mismatch: $1" >&2; return 1; }
}

if [[ ! -f "$wheel" ]]; then
  case "$tag" in
    v*)
      repo=tannerpolley/epcsaft
      tag_target="repos/$repo/commits/refs/tags/$tag"
      tag_sha_query=.sha
      ;;
    main-*)
      repo=tannerpolley/epcsaft-validation
      tag_target="repos/$repo/git/ref/tags/$tag"
      tag_sha_query=.object.sha
      ;;
    *)
      echo "unsupported ePC-SAFT release tag: $tag" >&2
      exit 1
      ;;
  esac
  release="repos/$repo/releases/tags/$tag"
  mkdir -p "$dir"
  download="$(mktemp -d "$dir/.download.XXXXXX")"
  trap 'rm -f -- "$download/$name"; rmdir -- "$download"' EXIT
  if download_error="$(gh release download "$tag" --repo "$repo" --dir "$download" --pattern "$name" 2>&1)"; then
    digest="$(gh api "$release" --jq ".assets[] | select(.name == \"$name\") | .digest")"
    target="$(gh api "$tag_target" --jq "$tag_sha_query")"
    [[ "$digest" == "sha256:$sha" ]] || { echo "release digest $digest != contract $sha" >&2; exit 1; }
    [[ "$target" == "$commit" ]] || { echo "tag target $target != contract $commit" >&2; exit 1; }
  else
    # Fallback is for unpublished releases. Keep other download failures visible.
    if release_status="$(gh api "$release" --jq .tag_name 2>&1)" || [[ "$release_status" != *"(HTTP 404)"* ]]; then
      printf '%s\n' "$download_error" "$release_status" >&2
      exit 1
    fi
    IFS= read -r main_checkout < <(git worktree list --porcelain)
    main_checkout="${main_checkout#worktree }"
    amine_checkout="$HOME/Workspaces/Engineering/Amine-Thermodynamics"
    for source in "$main_checkout/$wheel" "$amine_checkout/$wheel"; do
      if [[ -f "$source" ]] && check_wheel_hash "$source"; then
        cp -- "$source" "$download/$name"
        echo "Using unpublished Engine wheel from $source"
        break
      fi
    done
    [[ -f "$download/$name" ]] || { echo "release $tag is unpublished and neither checkout has a matching $wheel" >&2; exit 1; }
  fi
  check_wheel_hash "$download/$name"
  mv -- "$download/$name" "$wheel"
  rmdir -- "$download"
  trap - EXIT
fi
check_wheel_hash "$wheel"

read -r tag name sha < <(python3 -c '
import json; i = json.load(open("integration/mea_enrtl.json"))
print(i["tag"], i["wheel"], i["sha256"])')
dir="build/enrtl-wheels/$tag"
if [[ ! -f "$dir/$name" ]]; then
  mkdir -p "$dir"
  gh release download "$tag" --repo tannerpolley/Amine-Thermodynamics --dir "$dir" --pattern "$name"
fi
echo "$sha  $dir/$name" | sha256sum --check --strict --quiet

uv sync --frozen --group test

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git config core.hooksPath .githooks
fi
