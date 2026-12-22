# tts behaviour specification

`tts` is a local speech server for macOS on Apple Silicon. Programs send it text; it speaks the text through the default output device, one message at a time.

This document describes behaviour only. It is the single source for the implementation. If something is not covered here, choose the simplest behaviour consistent with it and add it to `docs/decisions.md`.

## 1. Principles

- One audio worker plays messages strictly in the order they were accepted.
- Configuration is explicit. A missing required key, an unknown key or an invalid value stops startup with exit code 1 and a message naming the key.
- Runtime failures of one message never stop the server or the worker.
- The server binds one address for REST, MCP and the web page.

## 2. Configuration

YAML. The first file that exists is used: `$TTS_CONFIG` (if set, it must exist), `$XDG_CONFIG_HOME/tts/config.yaml` (default `~/.config/tts/config.yaml`), `./config.yaml`.

Paths accept a leading `~`. Relative paths resolve against the directory of the config file.

| Key | Required | Rule |
|---|---|---|
| `host`, `port` | yes | listen address |
| `data_dir` | yes | holds `history.json` and `output/*.wav`; created if missing |
| `default_engine` | yes when `engines` has more than one entry | must name an entry of `engines` |
| `engines` | yes | map of engine name to settings. Only `qwen3` is supported; any other name is a startup error that lists the supported names |
| `engines.qwen3.model` | yes | model directory |
| `engines.qwen3.language` | yes | must be a language the model declares (case-insensitive) or `auto`; otherwise the startup error lists the accepted values |
| `engines.qwen3.default_voice` | no | must be a voice of the model; falls back to the top-level `default_voice` |
| `engines.qwen3.allowed_voices` | no | list of voices of the model; an unknown entry is a startup error; missing or empty means no restriction |
| `engines.qwen3.temperature` | no, 0.9 | greater than 0, at most 2 |
| `engines.qwen3.seed` | no | non-negative integer; the same text, voice and seed give the same audio |
| `default_voice` | yes | must be a voice of the default engine |
| `sample_rate` | yes | must equal the model's rate (24000) |
| `lead_silence_ms` | yes | 0 or more; see 7.2 |
| `save_wav` | yes | bool |
| `simplify_punctuation` | yes | bool; see 4 |
| `stream` | yes | bool; see 7.1 |
| `streaming_interval` | yes | seconds of audio per generated chunk, greater than 0; more than 2 counts as 2 |
| `streaming_warmup_seconds` | yes | 0 or more; see 7.3 |
| `idle_unload_seconds` | no, 600 | 0 disables; see 6 |
| `normalize_audio` | yes | bool |
| `target_lufs` | when normalizing | negative number |
| `true_peak_ceiling_db` | when normalizing | 0 or less |
| `min_duration_seconds` | when normalizing | 0 or more |
| `speed` | no, 1.0 | 0.25 to 4.0 |
| `duck` | no | section 8; absent means disabled |

`allowed_voices` at the top level is a startup error that says the key belongs inside an engine.

## 3. Messages

A message has: id, status, text, engine, voice, instruct, sender, session id, replay flag, audio file, error, arrival time, completion time.

Id: `msg_<YYYYMMDD>_<HHMMSS>_<NNN>` in local time, where `NNN` is a counter that is unique within the process (at least three digits).

| Status | Meaning |
|---|---|
| `queued` | accepted, waiting |
| `loading` | its turn has come, but the model is still being loaded |
| `playing` | audio has started |
| `paused` | held in mid-utterance |
| `completed` | played to the end |
| `cancelled` | stopped by a cancel request, or unfinished when the server last stopped |
| `error` | failed; `error` holds the reason |

A finished message stays available for 24 hours, then its id is unknown.

History is written to `<data_dir>/history.json` after every status change, through a temporary file and an atomic rename. At startup it is read back, and every unfinished message becomes `cancelled`. An unreadable history file is renamed to `history.json.corrupt`, logged as an error, and the server starts empty.

## 4. Text preparation

Control characters are removed, and any run of whitespace becomes one space; the ends are trimmed. With `simplify_punctuation: true`, commas are removed and `; : ! ? …` and dashes between words become full stops, without producing repeated full stops. A text with no letter or digit left counts as empty. The message keeps the caller's original text; only the synthesized text is prepared.

## 5. REST API

JSON in and out. Unknown request fields are ignored. Unknown paths and wrong methods answer 404 with the plain text `Not Found`. Every other error body is `{"detail": …}`. A malformed body or a wrong field type is 422; `detail` is then a list of `{"type", "loc", "msg"}` objects. A missing `text` gives type `missing` and loc `["body","text"]`.

### Message object

`{"message_id", "status", "text", "audio_file", "error", "engine", "sender", "voice", "session_id", "accepted_at", "jump_pane"}`. All keys are always present; unknown values are `null`. `audio_file` is an absolute path. `accepted_at` is the time the server accepted the message, in RFC 3339 with the local offset and whole seconds, for example `"2026-12-22T15:54:48+01:00"`; it is `null` for messages from a history file that does not have it yet. `jump_pane` is a string with the pane id, for example `"24"`. It is only resolved by `GET /state`; elsewhere it is `null`.

Every request, to any path, needs a known `Host`: `127.0.0.1`, `localhost`, `[::1]` or the configured `host`, each with any port. If `host` is `0.0.0.0` or `::`, every IP address is known, too, but no other name. Anything else gets 421 `Invalid Host header`, so that a foreign web page cannot read messages by pointing its own name to this computer.

Every `POST` with an `Origin` header that is neither `127.0.0.1`, `localhost` or `[::1]` (any port) nor equal to `Host`, or that is `null`, gets 403 `Invalid Origin header`, so that a foreign web page cannot make the server speak. Requests without the header (scripts, `curl`) are not affected.

### 5.1 `GET /`

The web page `web/index.html`, compiled into the binary, as `text/html; charset=utf-8`. Its last row shows the version, the commit and the commit time of 5.11. The server fills them in, escaped for HTML, so the page needs no request for them.

Each message in the list shows its arrival time: the time of day, with the date in front if it was not today. Jump and Replay are icon buttons of the same size, each with a tooltip that starts with its name.

### 5.2 `GET /health`

`{"status":"ok"}`. Never waits for the worker or the model.

### 5.3 `GET /voices`

`{"voices":[…], "default_voice":…, "default_engine":…, "engines":[{"engine","voices","default_voice","language","supports_instruct","loaded","available","error"}]}`. Voices are sorted. They come from the model's configuration file, so this works while the model is not loaded. `loaded` is true only while the model is in memory. After a failed load, `available` is false and `error` holds the reason.

### 5.4 `POST /say` → 202

Body: `text` (required), `voice`, `instruct`, `engine`, `sender`, `session_id` (strings or null), `replay` (bool, default false).

Checks, in this order:

1. Prepared text is empty → 422 `Text is empty after cleaning`.
2. Unknown engine → 400 `Unknown engine '<x>'. Configured engines: <a, b>`.
3. The engine's last load failed → 400 with that reason.
4. The voice defaults to the engine's `default_voice`. If `allowed_voices` is set and the voice is not in it, the first allowed voice is used and the substitution is logged as an error. The request still succeeds.
5. The voice is not one of the engine's voices → 400 naming the voice, the engine and the available voices.

Voice names are case-insensitive and are reported in lower case.

Answer: `{"message_id", "status":"queued", "queue_position"}`, where `queue_position` is the number of messages ahead that are not finished, including the current one.

### 5.5 `POST /cancel`

Body, all optional, may be missing entirely: `message_id`, `all` (bool). No target: cancel the current message. `message_id`: cancel that one. `all`: cancel the current and every waiting message. Answer: `{"cancelled":[ids], "queued":<number still waiting>}`. Unknown id → 404 `Unknown message ID: <id>`. A finished message, or nothing playing, gives an empty list and 200.

Sound stops within 150 ms. Generation stops too. A waiting message is dropped without being synthesized. A cancelled message has no WAV file. The next message then starts.

### 5.6 `POST /pause` and 5.7 `POST /resume`

Body optional: `message_id`. Answer for both: `{"paused":[ids affected], "queued":<number waiting>}`. Unknown id → 404 as above. A message that cannot be paused or resumed gives an empty list and 200.

Pause holds the sound within 150 ms; resume continues at the same sample. A paused message can be cancelled.

`/pause` without a target also sets a **queue hold**, even when nothing is playing: no new message starts while it is set. `/resume` without a target clears the hold and resumes the paused message. `/pause` with an id does not set the hold.

### 5.8 `GET /state`

`{"current": message or null, "pending":[…], "recent":[…], "queued":<number>, "paused":<queue hold>}`. `current` is the message that is `playing` or `paused`. `pending` holds `queued` and `loading` messages, oldest first, at most 25. `recent` holds finished messages, newest first, at most 25. Replays appear in neither list, but do appear as `current`. `queued` counts all waiting messages.

`jump_pane` is resolved for all rows with one registry read and at most one `wezterm` call per request (section 9). The page polls every 2 seconds, so the pane list may be cached for up to 2 seconds.

### 5.9 `GET /status/{message_id}`

The message object, or 404 `Unknown message ID: <id>`.

### 5.10 `POST /jump/{message_id}`

Resolves the pane again, then activates it (section 9). 200 `{"message_id", "pane"}`, with `pane` as a string like `jump_pane`; 404 for an unknown id; 409 when there is no session or no pane; 503 when the token is missing; 502 when the jump server fails.

### 5.11 `GET /version`

`{"version", "commit", "committed"}`, fixed when the program is built: the version, the first 12 characters of the git commit, and the time of that commit in UTC as RFC 3339. `-dirty` is appended to the commit if tracked files were changed. Without a git repository, `commit` and `committed` are `unknown`.

The version is the first of these that exists, without a leading `v`: the environment variable `TTS_VERSION` at build time, the result of `git describe --tags --match 'v*'`, the version of the package.

## 6. Model lifecycle

The model is used only on the worker thread. It is loaded at startup. If that load fails, the process exits with code 1. After `idle_unload_seconds` without current or waiting messages, the model is released and its GPU memory is freed. The next message loads it again and reports `loading` meanwhile. If such a reload fails, the message ends as `error`, the reason is kept, and later requests get a 400 until the server restarts.

## 7. Playback

### 7.1 Modes

`stream: true`: audio is played while it is being generated, in chunks of about `streaming_interval` seconds. `stream: false`: a message is generated fully, then played; the next waiting message may be generated during playback.

If generation falls behind, playback waits in silence and continues; no audio is lost, and the device is never fed stale data. Generation ends at the model's end marker or at a length limit: 250 frames (20 seconds) plus 12 frames per token of the text, at most 4096 frames (5 minutes 27 seconds). A text of more than 4096 tokens and an `instruct` of more than 1000 tokens are not spoken; the message ends as `error`. 1000 tokens are more than 4000 characters of English.

### 7.2 Output device

- One output stream stays open across messages. Opening it writes `lead_silence_ms` of silence first, because the system swallows the start of a freshly opened stream. This silence is never added per message and never appears in a WAV file.
- Any device rate and channel count works; pitch and duration stay correct.
- The server follows the system's default output device **without restarting**. A change counts after it has been stable for 2 seconds; then the stream is reopened. A message in progress continues on the new device, with at most the already buffered audio lost.
- If the device fails or none exists, the server retries every second. A device that can be opened but does not play counts as none. After 10 seconds without a device, the current message ends as `error` and the next is tried.

### 7.3 Loudness

Boost only: quiet speech is raised towards `target_lufs` (integrated loudness, ITU-R BS.1770-4); loud speech is not lowered. The gain is limited so that the true peak (4x oversampled) stays at or below `true_peak_ceiling_db`.

- Buffered: measured over the whole message. Shorter than `min_duration_seconds` or silent → unchanged.
- Streaming: the first `streaming_warmup_seconds` are generated before playback starts, one gain is measured from them and used for the whole message; later samples are limited to the ceiling. A message shorter than the warm-up is measured as a whole, with the same short-message rule.

### 7.4 Speed

Pitch-preserving time stretch (WSOLA, from the published algorithm, or a library). Exactly 1.0 bypasses it. Works in both modes. For streaming, added delay is at most 100 ms.

### 7.5 WAV files

With `save_wav: true`, a completed message is saved as `<data_dir>/output/speech_<YYYYMMDD>_<HHMMSS>.wav` (mono, 16-bit, model rate), holding exactly the audio that was sent to the device. If the name exists, `_2`, `_3` and so on is appended. A failed write is logged and leaves `audio_file` null; the message is still `completed`.

## 8. Ducking other applications

`helper/main.swift` lowers all other audio while speech plays. It is a separate app; the server only talks to its Unix socket: connect, send one line, read one line, close. Lines: `duck <level> <fade_down_ms> <fade_up_ms> <server pid>` and `unduck`.

| Key | Rule |
|---|---|
| `duck.enabled` | bool, required in the section; the others are required when true |
| `duck.socket` | path |
| `duck.level` | 0.0 to 1.0 |
| `duck.fade_down_ms`, `duck.fade_up_ms` | 0 to 5000 |
| `duck.hold_ms` | 0 to 60000 |

- `duck` is sent right before the first audible sample of a message.
- After a message ends, `unduck` is sent `hold_ms` later, unless another message starts first.
- Pause sends `unduck` at once; resume sends `duck`. Cancelling a paused message does not duck again.
- Socket calls run on their own thread and never delay speech. The timeout is 2 seconds; for `unduck` it is 2 seconds plus `fade_up_ms`, because the helper answers only after the fade. A failure is logged as a warning once until a call succeeds again.
- On a clean shutdown the server sends `unduck`.

## 9. Sessions and panes

Claude Code keeps one JSON file per running session in `~/.claude/sessions/`, with `sessionId` and `name`. Unreadable files are skipped.

**Pane lookup.** Names and pane titles are compared after removing leading characters that are not a letter, a digit or one of `/ ~ . _ -`. Panes come from `wezterm cli list --format json` (`pane_id`, `title`), with a 5-second timeout. `wezterm` is searched on `PATH`, then in `/opt/homebrew/bin`, `/usr/local/bin` and `/Applications/WezTerm.app/Contents/MacOS`. Exactly one matching pane is a result; none, several or an empty name is not.

**Activation.** `GET http://127.0.0.1:1337/jump?pane=<id>&t=<token>` with both values percent-encoded, a 5-second timeout and no proxy. The token is the trimmed content of `~/.claude/secrets/jump-token`. The token must never appear in a log, an error or a response.

## 10. MCP

Streamable HTTP at `/mcp`, server name `tts`. The server keeps no per-client state: requests work with a missing, unknown or old session id, so clients survive a server restart. `GET /mcp` answers 405.

The rules for `Host` and `Origin` are those of section 5. For `/mcp`, `Origin` is checked with every method.

| Tool | Arguments | Same as |
|---|---|---|
| `say` | `voice` and `text` required; `instruct`, `engine`, `sender` optional | `POST /say` |
| `pause`, `resume` | `message_id` optional | the REST calls |
| `cancel` | `message_id`, `all` optional | `POST /cancel` |
| `get_voices` | none | `GET /voices` |
| `get_status` | `message_id` required | `GET /status/{id}` |

Each tool and argument has an English description that tells a language model when to use it. The success result is one text item with the REST answer as indented JSON. A failure is a result with `isError: true` and one text item holding `{"error":"http_error","status_code":…,"response":…}`. An unknown tool is `isError: true` with `Unknown tool: <name>`.

**Attribution.** `say` reads the header `X-Claude-Code-Session-Id`. If the registry (section 9) has a name for it, that name is the message's sender, and the id is stored as its session id. Otherwise the `sender` argument is used, and the miss is logged as a warning. Attribution never fails a request. Over REST, `sender` and `session_id` are taken from the body unchanged.

## 11. Process

`tts serve` runs the server; `tts check-config` validates the configuration and exits; `tts --version` prints the version, the commit and the commit time (5.11), and `tts serve` logs them in its first line. Logs go to stderr with a timestamp and a level; message text is logged only at debug level. SIGTERM and SIGINT stop speech, write the history, send `unduck` and exit 0 within 3 seconds. A `say` that arrives after the stop has begun gets 503 `The server is stopping`.

The program may be started through a symbolic link, which can lie in another directory than `mlx.metallib`. It then runs under its real path, in the same process.

**Upgrade.** The server looks about once a minute at the path it was started with. If that path leads to another file than the running one, and still does at the next look, the server logs it and stops as after SIGTERM, so that launchd starts the new version. It waits with this as long as a message is unfinished, has ended less than 5 seconds ago, or the queue hold is set. If there is no file at that path, it goes on running.

## 12. Deliberate differences from the previous server

1. Only the Qwen3 engine; `voxtral` is an error.
2. A device change reopens the stream instead of restarting the process, so clients stay connected.
3. MCP sessions survive a restart.
4. Own configuration file and data directory; relative paths resolve against the configuration file; `audio_file` is absolute.
5. No interactive chat client, no model downloader, no generated API documentation pages. The key `models_dir`, which only the downloader used, is gone.
