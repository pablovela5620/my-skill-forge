# MCP servers and the Paseo daemon

Disclosed reference for the [`fleet`](../SKILL.md) skill. Read it before you
add or change an MCP server, or touch the Paseo daemon or its config. Both
follow the fleet loop: edit agent-fleet, push, converge.

## MCP servers

Declare each fleet MCP server once, in a `[mcp_servers.<name>]` block in
agent-fleet's `config/ruler/ruler.toml`. The fleet-wide agent rules live beside
it in `config/ruler/AGENTS.md`; the repo's root `AGENTS.md` is only for agents
working on agent-fleet. Sync runs Ruler for the personal and work Claude and
Codex profiles; Ruler owns instruction generation and the native MCP
configuration merges. The source is linked at `~/.config/ruler` (or
`$XDG_CONFIG_HOME/ruler`).

- Change a fleet server only in `ruler.toml`. `claude mcp add` or
  `codex mcp add` for a fleet server is drift that reverts on the next
  converge. Servers added by hand under other names survive Ruler's merge.
- Sync resolves stdio commands from the installed fleet tools and skips
  optional tools absent from that machine. Package pins own compatibility.
- Paseo is not a fleet MCP server. Agents launched by Paseo get its built-in
  tools from the daemon (`daemon.tools.enabled` in `config.json`): Claude
  in-process, other providers over a per-agent internal route. The external
  `/mcp` server for clients started outside Paseo stays off
  (`daemon.mcpServer.enabled: false`), so start agents in Paseo. Paseo 0.22
  removed `/mcp/agents` and `~/.paseo/local-credential`; sync prunes old
  `paseo` entries that point at them from the Claude and Codex configs.
- Ruler preserves unrelated configuration values; it normalizes Codex TOML
  formatting and drops comments on update. Fleet sync links skill packages,
  so Ruler skill copying stays disabled.
- New sessions pick changes up automatically; restart running sessions.

## Paseo daemon

Every machine runs the CLI daemon from the pixi `paseo` pin under a service
unit, which owns the daemon:

- Linux: `systemctl --user status|restart paseo` (linger required for boot
  start).
- macOS: `launchctl print|kickstart -k gui/$UID/sh.paseo.daemon` (starts at
  login).

Restart through the unit; a hand-run `paseo daemon start` fights it. Check
health with `paseo daemon status`.

Config is one file in git, `agent-fleet/config/paseo/config.json`: edit, push,
converge. `scripts/paseo_apply.py` renders the machine's tailnet IP and
restarts the daemon only on a fleet-initiated change, tracked by the
`.fleet-config-applied` shadow copy. UI edits are drift that reverts on the
next fleet change. State lives in `~/.paseo` (machine-local, survives binary
swaps).

Connected hosts let MCP tools reach another daemon by `serverId` (one hop).
Conductor registers every spoke; `scripts/paseo_apply.py` registers Conductor
on each spoke as `tcp://pablo-dl-server.ilish-ruler.ts.net:6767` and keeps
`~/.paseo/hosts.json` at mode 0600. Check with `paseo host ls`.

After a Paseo bump or a config change, run
`pixi run python -m scripts.service_smoke paseo` in agent-fleet (add
`--check-agent` to prove that a new Paseo agent lists the Paseo tools). The
Monday pin-bump runs it with `--ephemeral` when it bumps `paseo`.

The daemon has no password: auth is the daemon keypair plus relay pairing. One
web UI serves the fleet, `https://pablo-dl-server.ilish-ruler.ts.net:8767`
(PWA); pair a daemon into it with `paseo daemon pair`, then Add connection.
