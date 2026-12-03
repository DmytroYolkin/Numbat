#!/bin/bash
# Branch protection for main, as code (#1, #3). Needs repo admin rights: gh auth login.
# Every check listed here must already run on PRs, or PRs wait for it forever.
set -euo pipefail
repo="${1:-DmytroYolkin/Numbat}"
checks=(
  "report-check"                 # .github/workflows/report-check.yml (#1)
  "ros (colcon build + test)"    # .github/workflows/ci.yml (#3)
)
json_checks=$(printf '"%s",' "${checks[@]}"); json_checks="[${json_checks%,}]"
gh api -X PUT "repos/${repo}/branches/main/protection" --input - <<JSON
{
  "required_status_checks": {"strict": false, "contexts": ${json_checks}},
  "enforce_admins": false,
  "required_pull_request_reviews": {"required_approving_review_count": 1, "dismiss_stale_reviews": false,
                                    "require_code_owner_reviews": false},
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_linear_history": true
}
JSON
echo "main protected: 1 review, checks: ${checks[*]}"
