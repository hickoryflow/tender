#!/bin/sh
# Publishes a release for a tag with every file in a directory attached
# unchanged. Plain shell and curl, for GitHub or Forgejo Actions.
#
#   TOKEN=... sh scripts/publish-release.sh v1.2.0 dist
#
# It reads GITHUB_API_URL and GITHUB_REPOSITORY, which both set. An API URL
# ending in /api/v1 is Forgejo's, which takes uploads as a form; GitHub takes
# the raw file on its upload host. The release starts as a draft and is
# published only once every file is up, so Roundhouse never sees half a
# release. After a failure, delete the draft and run the workflow again.
set -eu

tag="${1:?usage: TOKEN=... sh scripts/publish-release.sh <tag> <dir>}"
dir="${2:?usage: TOKEN=... sh scripts/publish-release.sh <tag> <dir>}"
api="${GITHUB_API_URL:?}"
repo="${GITHUB_REPOSITORY:?}"
auth="Authorization: token ${TOKEN:?}"

call() { # method url [curl args...]
  m="$1" u="$2"
  shift 2
  curl -fsS -X "$m" -H "$auth" -H "Accept: application/json" "$@" "$u"
}

body="{\"tag_name\":\"$tag\",\"name\":\"$tag\",\"draft\":true}"
rel="$(call POST "$api/repos/$repo/releases" -H "Content-Type: application/json" -d "$body")"
id="$(printf '%s' "$rel" | grep -o '"id": *[0-9]*' | head -n 1 | grep -o '[0-9]*$')"
[ -n "$id" ] || { echo "no release id in: $rel" >&2; exit 1; }

for f in "$dir"/*; do
  name="$(basename "$f")"
  case "$api" in
    */api/v1)
      call POST "$api/repos/$repo/releases/$id/assets?name=$name" -F "attachment=@$f" >/dev/null ;;
    *)
      up="$(printf '%s' "$rel" | grep -o '"upload_url": *"[^"{]*' | sed 's/.*"//')"
      call POST "$up?name=$name" -H "Content-Type: application/octet-stream" --data-binary "@$f" >/dev/null ;;
  esac
  echo "uploaded $name"
done

call PATCH "$api/repos/$repo/releases/$id" -H "Content-Type: application/json" -d '{"draft":false}' >/dev/null
echo "published $tag"
