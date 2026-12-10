# Pre-registration tags: what each one proves

Checked 2026-12-04. Each `preregistration-*` tag of this repository is an annotated, SSH-signed tag
whose message holds the `sha256sum` lines of the pre-registered files in mixdyn. The tag's date is
the time-stamp; the hashes fix the files.

| Tag | Tag object | Tagged commit | Signature (`git tag -v`) | On `origin` (`git ls-remote`) | Hashes against mixdyn |
|---|---|---|---|---|---|
| `preregistration-m2` | `fa0c225` | `316fada` | good, ED25519 `SHA256:cy3fybwZf4zdPgd3ni7ngJyp2uLoibXuRvSnhRu5sYs` | yes, same object | 3 of 3 match |
| `preregistration-m4` | `6ab79af` | `5ddfe0c` | good, same key | yes, same object | 3 of 3 match |
| `preregistration-m5` | `3bd513d` | `bc52170` | good, same key | yes, same object | 3 of 3 match |
| `preregistration-r1` | `faaba08` | `8244f74` | good, same key | yes, same object | 1 of 1 match (this repository, `results/track_r/preregistration.md`) |

The hashes were checked twice: against mixdyn-private at the commits the tags name (`32cacdf` for
M2, `cc83d2a` for M4, `b864f6d` for M5), and against public `causaldyn/mixdyn` at `980bef4`. Both
give 9 of 9.

**The named commits are not public.** The public mixdyn repository does not hold `32cacdf`,
`cc83d2a`, `b864f6d` or `183ca75` (GitHub's API answers 422 for each). A reader outside the project
can check the files' bytes against the public repository, not the commit a tag names. CI job
`preregistration-tags` re-checks the bytes on every push against the public commit pinned in
`.github/workflows/ci.yml`. It does not check signatures: the runner has no allowed-signers file.
The signature check above was run on the maintainer's machine.

**Track R's pre-registration is this repository's own file.** `preregistration-r1` (2026-12-10,
14:51 UTC) tags `8244f74`, the merge of #29, and its message holds the SHA-256 of
`results/track_r/preregistration.md` at that commit, `7a171321d9a74c8467098bbe1cbef25b3325a26d70cf2b2dead135d166708136`.
The commit is public. The scored run started after the tag, from a clean checkout of it
with causal-hybrid-control at `5649d282` beside it, as the file states. CI job
`preregistration-tags` checks the bytes at the tagged commit and in the checkout.

**M3 has no tag.** Its pre-registration (`scorecard/preregistration/m3.md`, SHA-256
`d684b25ccae0e3574fe2f962097e399c9f400f0641e52431cf794e131763d924`, the same bytes on public
mixdyn `980bef4`) was frozen on 2026-11-17 at mixdyn commit `183ca75`, in a repository that was
private then. Nothing public dates it before the run. The six geo verdicts rest on M3.

GitHub's activity log of that repository dates it, and was exported on 2026-12-05 to
`results/preregistration_m3_github_activity.json`, because GitHub keeps the log for a limited
time. It records the branch `m3-scored` created at `183ca759` at 2026-11-17 20:22:16 UTC. M3's
instance was provisioned at 21:08 UTC the same day, 46 minutes later, and `183ca759` holds
`m3.md` with the SHA-256 above. The log is GitHub's, not the project's, but it is readable only by
the repository's admins, so an outside reader has the export, not the source. No post-run tag was
made: from now on the public mixdyn repository fixes the bytes, and a tag cannot date the file
before the run.
