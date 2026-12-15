# Risks

No design decisions are open. Eight risks are tracked.

| Risk | Mitigation |
| --- | --- |
| Each runtime controls models differently, and those interfaces change | One adapter per runtime behind a common interface; Phase 0 confirms each one; heartbeats report runtime versions |
| A proxy in the request path is one more thing that can fail | It only passes streams through, with no buffering, and runs independently of the control loop |
| Unloading a model ends the threads running on it | Drain before unloading, with a time limit reported to Roundhouse |
| Large downloads fill a disk | A disk limit in config, a fit check before every download, and rejected placements reported |
| WSL service and GPU behaviour differs from plain Linux | WSL is a named test target from Phase 0 |
| Three projects drift from the contract | One versioned OpenAPI file, mocks built from it, and Tender's version in every heartbeat |
| Installing runtimes touches Python environments, containers and GPU libraries | Pinned versions, an isolated directory per runtime, drivers left to the owner, and an unattended-install check in Phase 0 |
| An update channel can push code to every node | Releases signed with an offline key, updates started by an admin per node, and automatic rollback |
