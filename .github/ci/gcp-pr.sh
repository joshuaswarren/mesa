#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
set -euo pipefail

usage() {
  printf 'Usage: %s {dispatch|resolve} PR HEAD CHECKOUT SOURCE_RUN\n' "$0" >&2
  exit 2
}

[[ $# -eq 5 ]] || usage
command=$1
number=$2
head=$3
checkout=$4
source_run=$5
[[ "$number" =~ ^[1-9][0-9]{0,9}$ && "$source_run" =~ ^[1-9][0-9]{0,14}$ &&
   "$head" =~ ^[0-9a-f]{40}$ && "$checkout" =~ ^[0-9a-f]{40}$ ]] || usage

repository=${GITHUB_REPOSITORY:?}
case "$repository" in
  aurora-silicon/linux)
    base=main
    workflow=kernel-release.yml
    [[ "$checkout" == "$head" ]] || usage
    ;;
  aurora-silicon/mesa)
    base=aurora-wip
    workflow=asahi.yml
    ;;
  *) usage ;;
esac

load_pr() {
  local delay
  pr=$(gh api "repos/$repository/pulls/$number")
  [[ "$repository" == aurora-silicon/mesa ]] || return 0

  # GitHub computes the test merge asynchronously. Retry a pending result
  # while this is still the same open PR revision.
  for delay in 1 2 4 8; do
    if ! jq -e --arg head "$head" \
      '.state == "open" and .head.sha == $head and .mergeable == null' >/dev/null <<<"$pr"; then
      break
    fi
    sleep "$delay"
    pr=$(gh api "repos/$repository/pulls/$number")
  done
}

pr_is_eligible() {
  jq -e --arg repo "$repository" --arg base "$base" --arg head "$head" \
    --arg checkout "$checkout" --arg trusted "${AURORA_GCP_PR_AUTHOR_IDS:-}" '
    (.user.id | numbers | tostring) as $id |
    .state == "open" and
    (.author_association == "MEMBER" or .author_association == "OWNER" or
      ($trusted | split(" ") | index($id)) != null) and
    .user.type == "User" and
    .base.repo.full_name == $repo and .base.ref == $base and
    .head.repo.full_name == $repo and .head.repo.id == .base.repo.id and
    .head.sha == $head and
    (if $repo == "aurora-silicon/mesa" then
      .mergeable == true and .merge_commit_sha == $checkout
    else $checkout == $head end)
  ' >/dev/null <<<"$pr"
}

case "$command" in
  dispatch)
    load_pr
    if ! pr_is_eligible || [[ "$(jq -er '.user.id | numbers' <<<"$pr")" != "${GITHUB_ACTOR_ID:?}" ]]; then
      printf 'PR %s will use the GitHub-hosted check.\n' "$number"
      exit 0
    fi
    printf 'dispatched=true\n' >> "${GITHUB_OUTPUT:?}"
    request=$(jq -n --arg ref "$base" --arg number "$number" --arg head "$head" \
      --arg checkout "$checkout" --arg source "$source_run" --arg repository "$repository" '
      {ref: $ref, return_run_details: true, inputs: {
        build_runner: "gcp", pr_number: $number, pr_head: $head, pr_checkout: $checkout,
        pr_source_run: $source
      }} | if $repository == "aurora-silicon/linux" then .inputs.publish = "none" else . end')
    response=$(gh api --method POST \
      -H 'X-GitHub-Api-Version: 2026-03-10' \
      "repos/$repository/actions/workflows/$workflow/dispatches" --input - <<<"$request")
    run=$(jq -er '.workflow_run_id | numbers | select(. > 0)' <<<"$response")
    [[ "$run" =~ ^[1-9][0-9]{0,14}$ ]] || usage
    printf 'GCP run %s/actions/runs/%s\n' "${GITHUB_SERVER_URL:?}/$repository" "$run"
    trap 'gh run cancel "$run" --repo "$repository" || true; exit 130' INT TERM
    consecutive_failures=0
    while true; do
      if result=$(gh api "repos/$repository/actions/runs/$run" \
        --jq '.status + ":" + (.conclusion // "")'); then
        consecutive_failures=0
        case "$result" in
          completed:success) exit 0 ;;
          completed:*)
            printf 'GCP run %s concluded with %s.\n' "$run" "${result#completed:}" >&2
            exit 1
            ;;
        esac
      else
        ((consecutive_failures += 1))
        if (( consecutive_failures == 5 )); then
          printf 'Could not read GCP run %s after five consecutive attempts.\n' "$run" >&2
          gh run cancel "$run" --repo "$repository" || true
          exit 1
        fi
      fi
      sleep 30
    done
    ;;
  resolve)
    # Only the protected parent workflow may admit revisions to the runner.
    [[ "${GITHUB_EVENT_NAME:?}" == workflow_dispatch && "${GITHUB_REF:?}" == "refs/heads/$base" ]] || usage
    load_pr
    if ! pr_is_eligible; then
      printf 'PR %s is no longer eligible for the requested GCP revision.\n' "$number" >&2
      if [[ "$repository" == aurora-silicon/mesa ]]; then
        jq -c --arg requested "$checkout" \
          '{state, author_association, head: .head.sha, mergeable,
            requested_merge: $requested, current_merge: .merge_commit_sha}' >&2 <<<"$pr"
      fi
      exit 1
    fi
    repo_id=$(jq -er '.base.repo.id | numbers' <<<"$pr")
    author_id=$(jq -er '.user.id | numbers' <<<"$pr")
    source=$(gh api "repos/$repository/actions/runs/$source_run")
    if ! jq -e --arg workflow ".github/workflows/$workflow" --arg head "$head" \
      --arg base "$base" --argjson number "$number" --argjson repo_id "$repo_id" \
      --argjson author_id "$author_id" '
      .event == "pull_request" and .path == $workflow and .status == "in_progress" and
      .actor.id == $author_id and .head_sha == $head and .head_repository.id == $repo_id and
      any(.pull_requests[]?;
        .number == $number and .head.sha == $head and .head.repo.id == $repo_id and
        .base.ref == $base and .base.repo.id == $repo_id)
    ' >/dev/null <<<"$source"; then
      printf 'Run %s did not originate from the eligible PR author and revision.\n' "$source_run" >&2
      exit 1
    fi
    printf '%s\n' "$checkout"
    ;;
  *) usage ;;
esac
