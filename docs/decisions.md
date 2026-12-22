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
- The commit is read from git only if the source directory is the top of the repository. A source archive unpacked inside of another repository shows `unknown`.
- The build looks at git again when `HEAD`, the current branch, the index or the source changes. It does not notice that a repository was created around source that has been built already; after `git init`, touch `crates/server/build.rs` once.
- A body above 2 MiB gets 413 with a `detail`.
- The `Origin` of a `POST` is checked before the path, so an unknown path gives 403 to a foreign page, too. The web page works only when it is opened under `127.0.0.1`, `localhost` or `[::1]`; under any other name its buttons get 403.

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
- The 10 seconds without a device count per message, from the moment it needs the device. They do not run during a pause.
- An error of the engine in the middle of a message stops its sound at once.
- A message for which the model generates no sound ends as `error`.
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
- A wrong command line exits with 1, like a wrong configuration.
- A panic in one of the server's own threads ends the process with 1, so that launchd starts it again.
