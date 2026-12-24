# SE Evidence Row Contract

Use this reference for `$el-context-evidence`. The repository path may still
call this `stage2`, but the paper unit is SE.

## Minimal input

- `mention`

## Strongly recommended input

- `context_left`
- `context_right`
- `query_id`
- `meta`

Additional top-level fields are allowed and should usually be preserved.

## Allowed SE changes

- update `context_left`
- update `context_right`

## Expected invariants

- keep `mention` fixed
- keep the rest of the top-level row shape stable
- do not edit labels, candidates, or final linked-entity fields
- do not expose hidden gold answers

## Allowed `meta` additions

- `stage`
- `source_stage`
- `source_file`
- `context_updated`
- `source_context_left`
- `source_context_right`
