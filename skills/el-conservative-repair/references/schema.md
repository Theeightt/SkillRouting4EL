# SR Flat Row Contract

Use this reference for `$el-conservative-repair`. The repository path may still
call this `stage1`, but the paper unit is SR.

## Minimal input

- `mention`

## Strongly recommended input

- `context_left`
- `context_right`
- `query_id`
- `meta`

Additional top-level fields are allowed and should usually be preserved.

## Allowed SR changes

- update `mention`

## Expected invariants

- keep the rest of the top-level row shape stable
- do not edit labels, candidate lists, or final linked-entity fields
- do not expose hidden gold answers

## Allowed `meta` additions

- `stage`
- `source_stage`
- `source_file`
- `mention_updated`
- `memory_used`
- `source_mention`
