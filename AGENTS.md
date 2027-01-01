# Notes for anyone changing this app

For people and coding agents. The README is the owner's recall notes; this file
covers how the app is built and the rules it follows.

<!-- BEGIN shared: only edit in therepos/.github -->
## Shared rules

Only edit in therepos/.github.
These apply in every therepos repo. This repo's own rules, outside this section, win where they differ.

### Owner

- The owner is non-technical. Discuss first and show a plan or mock; change nothing until the owner says "build".
- Answer with the conclusion in plain words, one to three sentences. Explain only when asked.
- Say what was verified and what was not, and name what the owner should try: most things cannot be tested from here.
- When the owner corrects a name, wording or format, apply it everywhere in the same change and record the rule
  in AGENTS.md, so it is not corrected twice.
- Before adding a rule to a repo, read the shared rules: if it is already there, add nothing; if it holds for
  every repo, add it in therepos/.github.
- When a new technical term comes up, propose a one-line entry for GLOSSARY.md in therepos/.github: it is the owner's
  recall aid for technical words, not for everyday ones.
- On a voice call, do not read results aloud: say they are in the chat, and keep the talk for discussing the approach.

### Documents

- Recall notes are written for the owner: README.md, docs/ and guides. Rules are written for assistants: AGENTS.md.
- History, reasons and plans go in AGENTS.md or log.md, never in recall notes.
- Recall notes start at `## Usage` with no title, use `##` headings only, and end with References, then Resources.
- Usage is one line: what it does and where.
- A tree shows names only, with nothing beside the lines. Notes go under the tree, in its order, as
  `- **label** - text`.
- A note is one line, about 100 characters and 180 at most. It opens with a plain word, never code.
- A note says what the item is for, or the one thing easily forgotten. Leave out what the name already says.
- `ci-readme.yml` checks recall notes with `.github/scripts/lint-readme.py` from therepos/.github.

### Files

- AGENTS.md sits at the repo root. CLAUDE.md holds only `@AGENTS.md`, so every assistant reads the same rules.
- Workflows are named `ci-<name>.yml`. Helpers used only by workflows live in `.github/scripts/`.
- Interface text is for non-technical users: short labels, no jargon, errors that say what to do.

### App icons

- A guide, not a formula: the owner likes an icon that feels subtly raised without trying hard.
- The mark is flat: one bold shape in few colours, with no glow, gradient or depth drawn on it.
- The raised feel comes from the tile: choose one whose edge the phone can show. A dark tile fades softly from
  top to bottom and is never pure black, which hides the edge.
- Draw it at the scale of the other therepos icons, and mock it beside them on a light and a dark wallpaper
  before building.

### Safety

- Never commit tokens, passwords, LAN IPs, serial numbers, MAC addresses or personal data: most repos are public.
  Write `<host-ip>` in examples.
- No AI model names in commits, comments or docs.
- Push to `main` only as this repo's own rules say; with no rule, ask first. In some repos a push to `main`
  publishes a release.
- Run negative tests on a temp copy, never via `git checkout`, which drops uncommitted edits.
- Check each edit landed before reporting it.
- In cloud sessions use `gh api repos/...`: `gh pr` and other GraphQL commands are blocked there.
<!-- END shared -->

## What it is

A self-hosted web app with three tabs:

- **Restore**: sends photos through a ComfyUI workflow (Qwen Image Edit) to sharpen them.
  An uploaded photo waits (state `waiting`) until the person presses Restore; then it runs
  from a queue on disk with live progress, in Fast or Best quality. One photo at a time per
  account (`_one_restore`); a new upload replaces the one waiting.
- **Frame**: finds the face and frames the photo for a layout (Card, Pinterest, Instagram,
  Story, Profile picture, or a custom size), with drag/zoom and an optional caption strip.
- **Stickers**: 512×512 transparent WebP stickers for WhatsApp. A photo of a person is
  redrawn by the same ComfyUI workflow in an editable style (GPU queue); a cartoon is
  cut out as it is on the CPU (second, quick queue), optionally after the AI redraws it
  crisp ("polish", GPU queue).

Python (FastAPI), one HTML page with plain JavaScript, no build step, one Docker image.

## Design rules

1. **Whatever the owner does, any user can do from the app.** No steps that only work
   because someone read a chat or the code: fonts are added from the page, layouts are
   picked from a list, settings are remembered. If something needs configuring, the app
   says so on screen (e.g. the *Setup needed* page).
2. **Safe by default.** Sign-in is required unless `ALLOW_NO_LOGIN=true` is set on purpose.
   Anything that can stop another program (the GPU helper) asks in the page first.
3. **Nothing is lost silently.** Restores survive page reloads and restarts; a paused
   service is always started again (on finish, failure, timeout, shutdown or lease expiry).
4. **Plain words in the interface.** Short labels, no jargon, errors that say what to do.
   Descriptions are a few short sentences that say only what the person needs ("Most used
   first. Open models have public weights."). No semicolons or dashes, and nothing the
   screen already shows.
5. **Optional features stay optional.** Without ComfyUI the Restore tab says it isn't set
   up; without the GPU helper nothing is paused; without `SAVE_DIR` there is no Save button.
6. **Per-user data stays per user.** History and settings belong to the signed-in account
   (or the browser when sign-in is off). History is deleted after the time its owner picked
   in Settings (`keep_days`), or `RETENTION_DAYS` until they pick.

## Where things live

| File | What it does |
|---|---|
| `app/main.py` | Web server: sign-in middleware, history, restore and frame endpoints, settings |
| `app/card.py` | Face detection (YuNet), layouts and their framing numbers, caption drawing |
| `app/fonts.py` | Built-in and uploaded fonts, same-capital-height sizing, Chinese fallback |
| `app/jobs.py` | Queues: AI on the GPU (restores, cartoon stickers), OpenRouter, and CPU (cut-outs); progress, time left, GPU pause per batch |
| `app/sticker.py` | Cut-out mask (ISNet anime), anime upscaler, white-background cut-out, 512×512 WebP |
| `app/openrouter.py` | OpenRouter image API client: model list (popularity, open weights), edits, plain error messages |
| `app/keys.py` | Each account's own API keys, encrypted on disk (Fernet) |
| `app/comfy.py` | ComfyUI client: picks the workflow, edits it (input, size, seed, quality), live step progress |
| `app/gpu.py` / `app/broker.py` | App side / helper container that pauses systemd units over D-Bus |
| `app/auth.py` | Single-account sign-in with signed cookies and lockout; password changed in Settings (scrypt hash in `DATA_DIR/password`, overrides `AUTH_PASSWORD`) |
| `app/store.py` | History items and settings on disk under `DATA_DIR` |
| `app/static/` | `index.html` (the whole UI), `login.html`, `setup.html` |
| `tests/` | pytest suite, also run in CI |

## Things worth knowing

- **OpenRouter is a third model choice** (`quality` value `openrouter`), paid with each
  account's own key, saved from Settings and checked with OpenRouter's `GET /key` first.
  Keys are encrypted with `PORTRAIT_SECRET_KEY` or `DATA_DIR/keys.secret` and never sent
  to the page (only the last four characters). These jobs run in their own queue
  (`jobs.lane` = `cloud`) and never touch the GPU or ask to pause it. Edits go to
  `POST /images` with the picture as a data-URL input reference, sending only options the
  model lists (`aspect_ratio`, `resolution`, `quality`, `background`); the result is
  centre-cropped to the asked shape (`openrouter.fit`). Restores use
  `openrouter.RESTORE_PROMPT`, not the workflow's prompt. Tests use a stand-in transport
  (`openrouter.TRANSPORT`), never the real service.
- **The model list** (`openrouter.models`, read at most once an hour) joins two API reads:
  `GET /images/models` (which models take an input picture), `GET /models?output_modalities=image&sort=most-popular`
  (OpenRouter's usage order, and `is_open_weight` / `hugging_face_id` for the Open group;
  without it the list is newest first). No prices are shown (the owner's choice), so the
  per-model `/endpoints` reads are skipped. No website scraping.
- **Open weights on Hugging Face** (`openrouter._open_on_hf`): OpenRouter often leaves its
  marker blank, so each unmarked model is searched on Hugging Face's public API and counts
  as open only when the maker's own account (`HF_ORGS` maps makers whose account name
  differs) has a repository with exactly the model's name (`hf_match`; case, dots and
  dashes aside). Close names (Krea-2-Turbo for krea-2-medium-turbo) stay Closed on purpose.
  Answers are kept a day, at most `HF_MAX` lookups per list read, and the list waits at most
  `HF_WAIT` seconds; when Hugging Face fails, OpenRouter's marker stands.

- **Qwen Image Edit stays faithful near 1 megapixel.** Asking for much more makes it
  re-compose the photo, so restores run at about 1 MP in the target's shape and are then
  enlarged slightly (`comfy.model_size`). Sizes must be multiples of 16.
- **The prompt lives in the workflow file**, not in the code. The app only changes the
  Load Image input, the resize step, the seed and the fast mode switch.
- **Fast or Best quality** (`comfy.speed_switch`): the on/off node behind the
  `ComfySwitchNode` that feeds the sampler's steps; the side with fewer steps is Fast
  (the 4-step Lightning LoRA, CFG 1), the other is Best (40 steps, CFG 4). The other
  switches on the same node follow. No such switch, no choice in the page. The file's own
  setting is the default; each item keeps its `quality` and `steps`, and learned timings
  are kept per quality (`step.fast`, ...), since the fast mode steps quicker.
- **Best on another model** (`comfy.workflow_for`): if `COMFYUI_WORKFLOW_BEST` exists, Best
  runs it as it is and Fast runs the main workflow with its fast switch on; both files are
  re-read when either changes (`quality_info`). Text Encode Qwen Image 2.1 has `prompt` and
  `negative_prompt` on one node, so `set_prompts` picks the key by side, and follows text
  links (switches, previews) back to the literal text, as in an exported subgraph. It rounds
  images to multiples of 32, so `model_size` uses 32-pixel steps for such a workflow.
- **Choice labels** (`comfy.model_name`, `_labels`): the page names Fast and Best after the
  model file each workflow loads, without storage words (int8, fp8, convrot, image, edit),
  e.g. "Qwen 2511" / "Qwen 2.1"; Best gets "HQ" when both load the same model, and the
  plain "Fast" / "Best quality" when no loader names one. Ids stay `fast`/`best`, so saved
  choices keep working; each item keeps the label it ran under (`model`).
- **The GPU can be shared with another big program** (here a local LLM). Free memory is
  checked through ComfyUI before each restore; the helper pauses listed units only.
- **The Card layout and caption style were measured** from a hand-made GIMP card
  (1200×1541, caption cap height 31 px). Other layouts scale the caption by
  `min(width, height) / 1200`.
- **Framing**: the face box is a set share of the width and the eye line a set share of the
  height, per layout; custom sizes interpolate from their shape (`card.custom`).
- A restore takes about 5 minutes on an RTX 4000 SFF in Best quality (40 steps); Fast
  (4 steps) is much quicker but can be a little soft.
- **How long history is kept** (`store.keep_days`, `/api/history/keep`) has its own address,
  not `/api/settings`: a page saves all its settings at once, so an old open page could
  bring back a shorter time and delete pictures. If the choice can't be read, nothing is deleted.
- **Settings is a screen of its own** at `#settings` (`showScreen` in `index.html`), so Back
  leaves it and a reload stays on it. Only the question before pausing another program is a
  popup.
- **Dropped files** are taken only by the dashed box (`.drop`) on each tab; anywhere else a drop
  does nothing, so a photo is never replaced by accident.
- **Zooming the preview** (`zoomable`) is for looking only, on Restore and Stickers. On Frame
  the same gestures move the photo in its layout.
- **Open drop-downs** are as wide as their longest choice, which CSS can't change, so
  `fitOptions` cuts long labels to the column. It sets `option.label`; `option.text` stays whole.
- **Preview and history** (`makeLook`, `renderList` in `index.html`): the preview shows
  only the picture; its buttons, progress and arrows are in the form, as icons (`ICONS`,
  `data-icon`), and both columns are the same size on every tab. The
  preview always holds everything unfinished, plus what was just made or opened; the history
  lists only finished pictures, and an entry never changes. So changes make new items: Redo
  and Polish always did, and `/stickers/{id}/border` returns the drawing's other version
  (linked by `drawing`), making it once. Framed photos keep their photo (`source.jpg`), face
  and framing (`edit`) so `/api/photo/from-item` can open them again.
- **Stickers** follow WhatsApp's rules: 512×512, under 100 KB, 16 px margin, transparent
  (`sticker.compose`, `sticker.to_webp`). Finished stickers never expire (`store.expired`).
- **Cut-out models run on the CPU with onnxruntime**, no PyTorch: ISNet anime
  (`isnet-anime.onnx`, downloaded with a checksum in the Dockerfile to `/models`) and
  Real-ESRGAN x4plus anime 6B (converted from the `.pth` to ONNX, kept in `app/assets`).
  General-purpose cut-out models (BiRefNet, ISNet general) failed on cartoons in tests.
  Only the model's mask is used, never rembg's own cut-out (it greys soft edges).
- **AI stickers are drawn on plain white**, then cut out: near the outline white counts as
  background and is unmixed from edge colours (`sticker.cut_white`); this clears the gaps
  between hair strands that the mask alone leaves speckled.
- **Style prompts replace the workflow's prompts** by following the sampler's positive and
  negative inputs back to their text nodes (`comfy.set_prompts`). Built-in styles are in
  `store.STICKER_STYLES`; people edit their own copy in the page. *Cute anime* is the
  default because people preferred it; the prompt tells the AI to copy clothing as is,
  after it once invented a turtleneck.
- **Polish** (`store.POLISH`, editable per account) sends a cartoon through the same
  workflow with a "redraw it crisp, change nothing" prompt; the restore workflow's own
  prompt is for photos and avoids "cartoon". Tested on a 239×320 cartoon: sharper lines,
  same picture. The result is then cut out like any cartoon.
- **Plain backgrounds** (`sticker.flat_background`, `_clear_background`): the cut-out model
  can keep a patch of background enclosed by the drawing. Big flat patches of the edge
  colour that reach the outside are cleared unless the model is sure (mean mask ≥ 0.93),
  so a white cat on white is safe; outlines survive because only patches wider than ~4%
  count.

## Working on it

```sh
docker build -t portrait:local .
docker run --rm -v "$PWD/tests:/srv/tests:ro" portrait:local \
  sh -c "pip install -q pytest && python -m pytest -q tests"
docker run --rm -p 8080:8000 -e ALLOW_NO_LOGIN=true portrait:local   # try it
```

- Every push to `main` runs the tests and a smoke test, then publishes
  `ghcr.io/therepos/portrait:latest`; deployments with Watchtower update themselves.
  Keep `main` releasable, and run the tests before pushing.
- Test against stand-ins rather than the real ComfyUI or systemd where possible; a real
  restore pauses whatever the GPU helper is set to pause.
- Commit messages: a short summary line, then what changed and why. Commit with the
  GitHub no-reply email, not a personal address.
- Pin dependency versions in `requirements.txt`.

## Releases and local run

Moved from the old README.

```sh
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Every push to `main` builds and publishes `ghcr.io/therepos/portrait:latest`
(amd64 and arm64) after a smoke test. Tag `vX.Y.Z` to publish a versioned image.

## Bundled assets

| File | Source | Licence |
|---|---|---|
| `texgyreheros-bold.otf` | TeX Gyre Heros (Helvetica-style) | GUST Font License |
| `NotoSansTC-Bold.otf` | Noto Sans CJK TC | SIL Open Font License 1.1 |
| `face_detection_yunet.onnx` | OpenCV Zoo YuNet | MIT |
| `realesrgan-x4-anime6b.onnx` | Real-ESRGAN `RealESRGAN_x4plus_anime_6B`, converted to ONNX | BSD 3-Clause |
| `/models/isnet-anime.onnx` (downloaded at build) | SkyTNT anime-segmentation (ISNet), as published by rembg | Apache 2.0 |
