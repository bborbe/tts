# Decisions

What `docs/spec.md` leaves open and how the server handles it. Numbers are sections of the spec.

## Configuration (2)

- A key without a value counts as absent. A wrong value is an error even if the key has no effect, for example `target_lufs` with `normalize_audio: false`.
- An empty `TTS_CONFIG` or `XDG_CONFIG_HOME` counts as not set. `TTS_CONFIG` may start with `~`, because launchd does not expand it.
- `port: 0` is allowed and picks a free port. The log shows which one.
- A `default_voice` that is not in `allowed_voices` is accepted; rule 5.4.4 replaces it for each message.

## Messages (3)

- A message stays `queued` while it is generated and becomes `playing` with its first sample. After a reload it stays `loading` until then. It never goes back.
- While the model loads, the oldest waiting message is `loading`. If it is cancelled, the next one takes its place.
- A shutdown cancels all unfinished messages at once. The rule that they become `cancelled` at startup is needed only after a crash.
- The history is written by its own thread. Several changes in quick succession can end up in one write.

## Text preparation (4)

- `—`, `–` and `--` between words always count as dashes, a single hyphen only between spaces. `well-known` and `-5` stay, and so does `–` between digits.
- Repeated full stops of the original text become one, too.

## REST (5)

- `current` always means the message that is `playing` or `paused`. `/cancel` without a target therefore does nothing while the next message is still being loaded or generated.
- `/cancel` with both `message_id` and `all` cancels only the named message, because that destroys less.
- `null` is accepted for optional texts, but not for `replay` and `all`.
- Cancelling a message that was paused by `/pause` without a target keeps the queue hold. `/resume` with an id keeps it as well.
- The hold also stops a message that is being generated but is not heard yet.
- `recent` is sorted by the time a message ended.
- `queued` counts replays that wait, although they are in no list.
- `default_voice` in `/voices` is the voice a message gets without `voice`: the engine's own default if it has one, otherwise the top-level one.
- `supports_instruct` is always `true`, since the engine interface has no information about it.
- `jump_pane` and `pane` are strings such as `"24"`, although `wezterm` lists numbers, because the previous server sent strings.
- The version and the commit are read from git only if the source directory is the top of the repository. A source archive unpacked inside of another repository shows `unknown`.
- The build looks at git again when `HEAD`, the current branch, a tag, the index or the source changes. It does not notice that a repository was created around source that has been built already; after `git init`, touch `crates/server/build.rs` once.
- A body above 2 MiB gets 413 with a `detail`.
- `Host` and `Origin` are checked before the path, so an unknown path gives 421 or 403, too.
- With `host: 0.0.0.0` or `::`, other computers reach the server under its IP address, but not under a name such as `mac.local`. A page can only be rebound to this computer under a name, never under an IP address. No setting allows a name in addition to the usual hosts. `host` allows its own value, but it is also the address the server listens on: with `host: mac.local`, the server listens only where that name points to, so clients that use 127.0.0.1 may no longer reach it, and with a name that this computer cannot resolve it does not start.

## Model (6)

- If a reload fails, all waiting messages end as `error`, because the model does not come back before a restart.
- A model that cannot be loaded at startup ends the process, as the spec says. `/voices` can show the reason only for a failed reload.
- After a panic in the engine, the engine is dropped and loaded again for the next message.

## Playback (7)

- The output stream is opened for the first message and then stays open.
- Speed is applied before loudness, so the measured level is the one that is heard. Durations in the loudness rules are those before the change of speed.
- The warm-up belongs to the loudness measurement. With `normalize_audio: false`, playback starts with the first chunk.
- With `streaming_warmup_seconds: 0`, the gain comes from the first chunk.
- Integrated loudness needs at least 400 ms. Shorter sound is left unchanged, whatever `min_duration_seconds` says.
- The limiter for streaming works 0.2 dB below the ceiling, because true-peak meters differ slightly.
- After a change of device, a message continues at the last sample the old device got, so nothing is lost.
- If the audio callback does not run for 3 seconds, for example after the computer slept, the stream is reopened.
- A failed or stalled stream is opened again at most once per second. Only the first of several failures in a row is logged above level `debug`.
- The 10 seconds without a device count per message, from the moment it needs the device. They end when the lead silence of a stream has been played, not when it is opened. They do not run during a pause.
- An error of the engine in the middle of a message stops its sound at once.
- A message for which the model generates no sound ends as `error`.
- WAV files are never deleted, although their messages are forgotten after 24 hours.
- A message that reaches the length limit is played and `completed`; the log has a warning.

## Ducking (8)

- An empty answer and one that starts with `error` count as failures.
- After a failure, only the newest waiting command is sent. Otherwise a helper that hangs would work off old commands later.
- A shutdown waits for the answer to `unduck` for at most 2.5 seconds. A longer fade goes on in the helper after the server has ended.

## Sessions (9)

- If several files name the same session, the newest counts.
- If the list of panes cannot be read, no message has a pane. This is logged once until it works again.

## MCP (10)

- Own implementation on top of the HTTP routes: every request gets one JSON answer. A library would have been more code to adapt than to write.
- All methods except `POST` get 405, not only `GET`.
- The bodies of 403, 405 and 421 have the usual `{"detail": …}` form.
- Missing or mistyped arguments are reported like a 422 of the REST API.
- A `say` without the session header counts as a miss and is logged as a warning, too.

## Process (11)

- `RUST_LOG` sets the log level: `error`, `warn`, `info` (default), `debug` or `trace`.
- Values from requests are escaped and cut to 60 characters in the log.
- A wrong command line exits with 1, like a wrong configuration.
- A program that was started through a link starts itself again under its real path with `exec`, because MLX looks for its kernels next to the path of the start. The environment variable `TTS_STARTED_AS` carries the process id and the path of the link over that step and is removed right after it. It also prevents a second `exec`.
- What counts for an upgrade is the file that a restart would start, found by device and inode, not the running file itself. During an upgrade Homebrew takes the link and the old folder away before the new ones are there. To end then would leave launchd with nothing to start.
- A tool that signs the program after the installation replaces it by a new file under the same path. That counts as an upgrade, too, because the running program is then not the one that macOS and firewalls know. It costs one restart while nothing is spoken. Two looks have to find the same new file, so signing within a minute after an upgrade does not cause a second restart.
- A message is `completed` when the device has taken its last sample. Bluetooth plays it noticeably later, so an upgrade waits 5 seconds after the last message. SIGTERM does not wait: it is meant to stop speech at once.
- The queue hold postpones the restart, because it is not saved and the new process would speak.
- A panic in one of the server's own threads ends the process with 1, so that launchd starts it again.
