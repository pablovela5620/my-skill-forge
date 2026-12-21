# Neon delegation from Claude Code

Gemini 4 Neon is a strong source of optimization ideas: in a speed
hill-climb it returned a ranked list of speed ideas, and most of them were
adopted. Use it as an **advisor**: it reads the code and ranks ideas, and a
Claude worker (or the parent) implements and measures them. Read this file
after routing work to Neon.

## Host and sign-in

Paseo runs Neon through its `antigravity` provider, which runs the
Antigravity CLI (`agy acp`) and reads agy's login. The login is per host.
On 2026-12-21, `provider diagnostic antigravity` reported Ready on
pablo-dl-server (Conductor) and pablo-m5-pro, and "Authentication required"
on dgx-spark, pablos-mac-mini, pablo-ubuntu and pablo-alienware. Launch Neon
on a Ready host. Check a host read-only with
`paseo --host <host>.ilish-ruler.ts.net:6767 provider diagnostic antigravity`.
To launch on another host, pass its `serverId` from `list_hosts` to
`create_workspace` and `create_agent`; the fleet skill's "Working on another
machine" has the address rules.

- To sign in another host, Pablo runs plain `agy` in a Paseo terminal on that
  host and pastes the authorization code back. Over SSH, agy writes a
  different login that the Paseo daemon does not read. `agy models` lists
  `gemini-4-neon` when the login works.
- If Paseo still reports "Authentication required" after sign-in, run
  `paseo provider diagnostic antigravity`, then `paseo provider ls`.
- The provider hangs when the host's GNOME keyring is locked. If a launch or
  the first turn hangs, report the locked keyring to Pablo.

## Launch settings

Use provider `antigravity`, model `gemini-4-neon`
(`antigravity/gemini-4-neon`), and its default `high` thinking.

Launch Neon in `full-access` mode (Pablo's decision, 2026-12-06): set
`settings.modeId: "full-access"` in `create_agent` (CLI: `--mode full-access`).
This exception is for Neon only; Codex stays in `auto-review` as
[`codex.md`](codex.md) says. Other modes cost the parent a turn per tool
call: in `plan` mode one Neon advisor asked permission for each file read,
about 60 prompts.

Set the mode at launch. A later switch with `set_agent_mode` is blocked by
Claude Code's auto-mode classifier as undermining oversight. If the launch in
`full-access` is refused too, report it to Pablo and stop there.

## Prompt

Full access makes the prompt the scope boundary. State:

- the goal, the metric, and how it is measured;
- the files and directories to read;
- the edit scope: "advisor only, do not edit files", or the exact files it may
  edit;
- the result: a ranked list of ideas, each with the expected gain, the files
  it touches, and the risk;
- the repo's GitHub identity rules, if the task touches git.

## Dispatch and collect

Call `create_agent` with the workspace ID, provider and model, the prompt, and
`settings.thinkingOptionId` and `settings.modeId`. Right after launch, check
`currentModeId` (`full-access`) and `pendingPermissions` (empty).

Record the host, agent ID, and workspace. Stay subscribed (`subscribe: true`
on `create_agent`, the default for an attached agent; `subscribe_agent`
otherwise), end your turn, and wait for the completion notification. Do not
poll `paseo ls`, `paseo logs` or `get_agent_activity`. If the final response
is truncated, read the full text with `get_agent_activity`.

Send a message to a running Neon agent with `activeTurnBehavior: "steer"`
(CLI: `paseo send --behavior steer`), never `queue`: a queued message waits
for the whole turn to end. Antigravity cannot join a turn mid-run, so even a
steer can sit pending. Right after you send, check the result. If Paseo
reports the message as queued or waiting and it cannot wait for the turn to
end, send one short `interrupt` message; it carries the waiting messages ahead
of it. Send each text once: a resend duplicates it.

Verify each idea before you act on it: Neon advises, the parent decides and
measures. When the result is collected, archive the agent with
`archive_agent`.
