Keep this release matched to ai-demos/recipes/cua-driver and update both
agent-fleet pins together. The source is the release's `-skills.tar.gz`, which
equals `libs/cua-driver/rust/Skills/cua-driver/` at the tag; the monorepo
archive is far larger. Copy every file in it, and keep
fleet-integration.patch as the only local change: rebase it on the new
SKILL.md. Autobump skips this skill on purpose: the monorepo mixes components
and GitHub marks stable driver tags as prereleases, so bump the paired
packages by hand.
