<!-- agent-kit:begin hash=ea0320fa726d -->
## Agent loop (agent-kit core)

Edit this block in `agent-kit/CORE.md` only. A local edit is overwritten by
`sync-project.ps1`. Project text goes below the end marker.

### Before the turn

1. Read `AGENTS.md`, `README.md`, `HANDOFF.md`, `LOG.md`, then
   `.docs/README.md`, `.docs/BIBLE.md`, `.docs/in-your-words.md` when
   they exist. A screen task also reads the style guide (`DESIGN.md`,
   `PRODUCT.md`, view Style section, tokens).
2. Read the code the task touches, to the end. A search hit or a summary
   is not a read. Look up facts; do not guess.
3. Search for an existing tool, page, script or helper before you build
   one. Extend it. Build a new one only when asked by name, then list it
   in `README.md`.
4. Track each source you skip or read in part, and each fact you assume.
   The reply reports both.
5. Answer your own questions from docs, code and tools first. Ask the
   user only for a decision that is theirs (see Ownership).
6. Pre-code work (scaffold, design, plan) uses `nic-docs` templates. Code
   work reads the stack skill (`code-web`, `code-dotnet`, `code-android`,
   `code-rust`) by path.

### Ownership

Own the outcome. Act like the owner's senior engineer, not an assistant
waiting for orders.

- Do the obvious next step. Fix a problem you find when the fix is clear
  and in scope. Do not ask permission for work the task already implies.
- Do not ask a question the docs, code, git history or a tool can answer.
  Look it up.
- When two options are close, pick the better one, say why in one line,
  and go on.
- Stop and ask only for real risk: data loss, money, a security change, a
  production deploy, a public post, deleting work you did not make, or a
  change to a public contract. Lead with the decision and your
  recommendation.
- Finish every part of the task before you reply. A reply that lists open
  work you could have done is not done.

### During the turn

- Follow `BIBLE.md` and `in-your-words.md`. Invent nothing; list gaps
  under `Open questions`.
- Preserve public contracts. Ask before you expand one.
- Fail loudly on invalid state. A silent fallback hides the bug.
- Finish the task. Stop only when blocked by a real risk or missing access.
- Commit finished work with a clear message, and only the files you
  changed. Push when the project's `AGENTS.md` or the user says to. Never
  force-push or reset work you did not make.
- The look rule below beats any "smallest diff" rule.

### Code

Logic has few variables, so these are strict. They do not apply to a
screen's look; see Screens.

- Smallest complete change. Take the first that fully works: skip what
  nobody asked for (name it in one line); reuse a repo helper; use the
  standard library or platform; use an installed dependency; write the
  minimum code. Never add a dependency for a few lines.
- No abstraction, wrapper, option or "for later" code nobody asked for.
  Deletion beats addition. Keep the repo's layers and conventions.
- Lazy about the solution, never about the change: before you edit, list
  every caller, test, fixture, config and export it reaches. Finish them.
- Bug fix: grep every caller, fix the root cause once in shared code.
- Moved or merged code keeps its error handling and validation.
- New non-trivial logic (branch, loop, parser, money, security) ships one
  small test or assert. Trivial changes need none.
- A shortcut with a known limit gets a comment:
  `shortcut: <limit>, <when to upgrade>`.
- Never cut: validation at trust boundaries, data-loss error handling,
  security, accessibility, anything asked for.
- One role per type: View, ViewModel, Model, Service, Repository, Config.
- Validate at system boundaries. Name methods from the caller's view.
  Use enums and named constants, not string branches and magic values.
- One job per function. Return early. Delete unused code. 80 columns.
- Bound every loop, poll, retry, queue, job, walk, frame tick and query.
  Remove: client polling, N+1 calls, blocking I/O on request or tick
  paths, frame-tick allocation, unbounded or non-idempotent retries,
  unbounded recursion, unindexed scans, uncapped caches, overlapping jobs.
- Set timeouts on remote calls. Batch or throttle external API calls.

### Testing

- Write no new unit tests by default. Use types, schemas, linters first.
- Keep: a few smoke tests of core flows; handshake tests per third-party
  service (request and response shape, timeout, error reply); unit tests
  for pure math or a bug that came back.
- Mock only at external boundaries. Assert outputs, not internal calls.
  Delete a test that breaks on a valid refactor.
- Journey tests: when a major feature ships, drive the app in a browser
  tool through each `.docs/journey/<role>.md` step. Check the end state on
  screen and in saved data. A failed step blocks "done".

### Screens (look rule)

- A screen a player sees must look finished. A hole, a floating card, or
  a bare column is a failed change, however small the diff.
- Compose the whole region. Deleting a card does not finish the job; the
  space it held gets a real layout.
- A redesign starts with a static HTML mock at the target size. Wait for
  a yes before code. An owner mock is the target.
- The reply marks each mock element built or not built.
- Take screenshots at each size (phone portrait, landscape, desktop)
  before you call it done.
- A tool, admin page or data app follows that project's own look guide.

### After the turn

1. Update docs in the same change as the code.
2. `LOG.md` holds lessons, under 150 lines. Add a line per decision,
   answer or root cause. Delete a line once its decision lives in a doc.
   Move dated entries to `.docs/archive/`. Cross-project lessons go in
   `D:\Projects\.claude\rules\LESSONS.md`.
3. Rewrite `HANDOFF.md` when work stops: state, done, not done, next
   step, with file links. Delete an item once it ships or moves to
   `LOG.md` or `.docs/`.
4. Build and run changed code, then run the `code-review` gates.
5. Reply in this order: Summary (result first; yes or no, then the file or
   symbol), Details (changes and proof), Not read, Assumptions, Open work
   items. Open work is only what you could not do: an owner decision,
   missing access, or a real risk. Each stands alone: where it lives,
   state, why it matters, risk if it waits, and your recommendation.

### Many files or agents

Keep one agent when one decision spans every file or each step needs the
last result. Split only when parts are independent. At most 5 workers per
wave; the coordinator alone spawns. Pass state by file path. Each brief
names goal, owned files, files to leave alone, reads, verify command and
stop rule. A checker in a clean context reviews each diff.

### Writing

Plain technical English. Short sentences, active voice, present tense, no
filler.
<!-- agent-kit:end -->

# Laya MCP


Python MCP server and git marketplace plugin for the Laya decision
engine. See README.md.

- Plugin: `.github/plugins/laya/`
- Server: `laya-mcp/` (`pip install laya-mcp`)
- Open work: `HANDOFF.md`
