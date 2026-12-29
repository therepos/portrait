# portrait

A small self-hosted web app with three tools:

- **Restore:** sharpens blurry or small photos with AI (through your ComfyUI, or a paid
  OpenRouter model with each person's own API key).
- **Frame:** finds the face and frames the photo for a layout (Pinterest pin, Instagram
  post, story, profile picture, the original card, or your own size). Drag and zoom to
  adjust, and optionally add a white caption strip reading `date | name`.
- **Stickers:** makes 512×512 see-through WhatsApp stickers: a photo of a person is
  redrawn as a cartoon by AI, or a cartoon or drawing is cut out as it is.

It started as a replacement for a manual GIMP routine for captioned portrait cards.

Works from a phone or a desktop browser. Chinese names are supported.
Optionally, it can send the framed crop through a ComfyUI workflow (for example
Qwen-Image-Edit) to restore blurry or small photos at exactly card size.

## Run it

Any machine with Docker:

```sh
mkdir portrait && cd portrait
curl -fsSLO https://raw.githubusercontent.com/therepos/portrait/main/docker-compose.yml
mkdir -p output
docker compose up -d
```

Open `http://<machine-ip>:8080`.

Or without compose:

```sh
docker run -d --name portrait -p 8080:8000 ghcr.io/therepos/portrait:latest
```

### Save to folder (optional)

With `SAVE_DIR` set and a folder mounted there, the page shows a **Save to folder**
button that writes `<first name>.png` into it (never overwrites; repeats become
`name-2.png`). The container runs as user 1000, so the folder must be writable by
that user. Without `SAVE_DIR`, only **Download** is offered.

### Update

```sh
docker compose pull && docker compose up -d
```

## Using it

Each tab has its form on the left, a preview of the same size on the right, and a history
below. All buttons are in the form, as icons: hold the pointer over one to see what it does.
They act on the picture in the preview.

**Restore tab:** choose a photo, or drop it on the dashed box beside **Choose**. It waits in
the preview until you press **Restore**; choosing another one replaces it. If there is more
than one **Model** to pick from (see below), choose before starting; the choice is
remembered. The photo is then restored by AI in the background, with a progress bar and
time left. Leave the page and come back; it keeps running. Photos are restored one at a
time, so the next one can be chosen when this one has finished or been cancelled. A finished photo can be downloaded, framed,
made into a sticker, or done again with **Redo**, which uses the chosen model.

**Checking details:** on the Restore and Stickers tabs, click the preview (or pinch) to zoom
in. Once zoomed, drag to move, scroll to zoom further, and click again to go back.

**History:** finished pictures are listed under each tab, to download or delete, and never
change. Click one to open it in the preview and work on it: **Redo** or switching **White
outline** adds a new version beside it, and a framed photo opens with its layout, caption
and framing, ready to change and download again.

**Frame tab:**

1. Pick a photo (or use **Frame** on a restored one).
2. Choose a layout. **Custom size…** takes any width and height and can be saved by name.
3. Drag the photo in the preview to move it; scroll or pinch (or the slider) to zoom.
   **Reset framing** goes back to the automatic framing.
4. Optional: **Add caption** with a date, a name and a font. **Add font (.ttf or .otf)…** uploads your
   own `.ttf`/`.otf` files (kept on the server only); characters a font lacks, such as
   Chinese, fall back to the built-in Noto Sans TC.
5. **Download** or **Save to folder**.

Layout, caption, font and saved custom sizes are remembered per account (or per browser).

| Layout | Size |
|---|---|
| Card | 1200×1541 |
| Pinterest pin | 1000×1500 |
| Instagram post | 1080×1350 |
| Story (Instagram, TikTok, Pinterest) | 1080×1920 |
| Profile picture | 1080×1080 |

**Stickers tab:**

1. Pick a picture (or use **Sticker** on a restored photo) and choose its type. On a wide
   screen the picture shows beside the form, then the sticker as it is made:
   - **Photo of a person:** the face nearest the middle is cropped head to chest and
     the AI redraws it in a **style** (*Cute anime* by default, or *Webtoon*). Styles are
     plain-language descriptions you can edit, add or delete with **Edit**; **Bring
     back the built-in styles** undoes your changes. Press
     **Redo** on a sticker for another version; the arrows go between them.
     Needs ComfyUI or an OpenRouter key, takes a few minutes, and asks first if the graphics
     card has to be freed, like a restore.
   - **Cartoon or drawing:** cut out as it is, keeping its colours, in a few seconds on
     the CPU. Small pictures are enlarged first with an anime upscaler. With **Polish with
     AI first** (on by default when ComfyUI is set up) the AI first redraws the picture
     crisp and clean, keeping it the same, which helps small or blurry pictures; it takes a
     few minutes. The polish instructions can be edited in the page. A plain cut-out can
     be polished later with **Polish**. A plain-colour background is cleared even
     where the cut-out model keeps a patch of it (say, between a tail and a body).
2. **Model** (only for AI stickers, when there is more than one to pick from) works as on the
   Restore tab.
3. **White outline** adds the usual sticker border (switching it with a finished sticker open makes the other version).
4. Each sticker can be downloaded (`.webp`), tried again (AI ones: a new drawing, same
   style or polish), or deleted. **Download all (.zip)** and **Save all to folder** (into
   `stickers/` in `SAVE_DIR`, skipping ones already there) keep a backup.

To add one in WhatsApp: open the sticker tray in a chat, tap **Create** and pick the
downloaded file. Stickers are 512×512, under 100 KB, with a 16 px margin, as WhatsApp
asks. A restored photo can be sent here with **Sticker**.

Stickers are kept until you delete them, whatever the time picked in Settings.

**Kept for:** restored and framed photos are deleted after 7 days. Each person can pick another
time, or keep them until deleted, in **Settings > History**. Picking a shorter time asks before it
deletes anything. `RETENTION_DAYS` sets the time for people who haven't picked one. With
sign-in off, each browser only sees its own (a random id in a cookie). Mount `/data` to keep them across container updates.

## Sign in

Set `AUTH_USERNAME` and `AUTH_PASSWORD` and every page and API needs signing in first.
History then belongs to the account instead of the browser, so it is the same on every
device; whatever a browser made before signing in moves into the account. Sessions last
30 days; changing the password signs everyone out. Wrong passwords are slowed down and
lock out for 15 minutes after 10 tries. Keep the password out of version control, for
example as a Portainer stack variable:

```yaml
    environment:
      AUTH_USERNAME: ${PORTRAIT_USERNAME:?set it in the stack}
      AUTH_PASSWORD: ${PORTRAIT_PASSWORD:?set it in the stack}
```

Once signed in, **Settings > Account** sets a new password from the
page. It is kept as a salted scrypt hash in `DATA_DIR/password` (mode 600) and from then on
replaces `AUTH_PASSWORD`; it signs out every other browser.

Forgot the password? Delete `DATA_DIR/password` (if the password was changed in Settings)
and sign in with `AUTH_PASSWORD`; to set another one there, change it and restart the
app. The sign-in page says so under *Forgot password?*.

Without a username and password the app only shows a *Setup needed* page. To run it
with no sign-in, for example only on a home network, set `ALLOW_NO_LOGIN=true`; history is
then kept per browser.

## How the framing works

A face detector ([YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet))
finds the largest face and its eyes. The photo is scaled so the face box is a set share
of the width, the face is centred, and the eye line sits a set share from the top. Each
layout has its own numbers (`app/card.py`; the Card's were measured from a hand-made
card); custom sizes are interpolated from their shape.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SAVE_DIR` | unset | Folder inside the container for **Save to folder** |
| `DATA_DIR` | `/data` | History and restore queue; mount it to keep them across updates |
| `RETENTION_DAYS` | `7` | Days history is kept for people who haven't picked their own time in Settings (stickers are kept) |
| `AUTH_USERNAME`, `AUTH_PASSWORD` | unset | The sign-in (see below). Without them the app only shows a setup notice |
| `ALLOW_NO_LOGIN` | `false` | `true` runs the app with no sign-in, open to anyone who can reach it |
| `MAX_QUEUED` | `5` | Unfinished restores and stickers one person may have at once |
| `COMFYUI_URL` | unset | ComfyUI address, e.g. `http://comfyui:8188`. Enables **Restore with AI** |
| `COMFYUI_WORKFLOW` | `/config/comfyui-workflow.json` | API-format workflow file |
| `COMFYUI_WORKFLOW_BEST` | `/config/comfyui-workflow-best.json` | Optional second workflow for **Best quality** (see below) |
| `COMFYUI_TIMEOUT` | `900` | Seconds to wait for one restore |
| `COMFYUI_MEGAPIXELS` | `1.0` | Size the model works at; the result is scaled to the card |
| `GPU_HELPER_URL` | unset | Address of the GPU helper container (see below) |
| `RESTORE_VRAM_GB` | `16` | Free GPU memory a restore needs before it runs |
| `MAX_UPLOAD_MB` | `40` | Largest accepted upload |
| `MAX_PHOTOS` | `20` | Uploaded photos kept in memory for re-rendering |
| `STICKER_MODELS` | `/models` | Folder holding `isnet-anime.onnx` (included in the image) |
| `PORTRAIT_SECRET_KEY` | unset | Secret that encrypts saved OpenRouter keys; unset, a random one is kept in `DATA_DIR/keys.secret` |
| `OPENROUTER_MODEL` | `google/gemini-3-pro-image` | Model suggested until a person picks another |
| `OPENROUTER_TIMEOUT` | `300` | Seconds to wait for one OpenRouter picture |

## AI restore with ComfyUI

1. In ComfyUI, open your restore workflow and use **Export (API)**.
2. Mount the file at `/config/comfyui-workflow.json` and set `COMFYUI_URL`.
   If ComfyUI runs in Docker on the same host, put both containers on one network.

The app changes only these things in the workflow: the image fed to its single
**Load Image** node, the resize step in front of the model (an automatic resize such as
`FluxKontextImageScale` is replaced by an exact resize), the sampler seed, and the fast
mode switch if there is one. The prompt and models come from your file.

**Fast or Best quality:** if the sampler's steps come from a **Switch** node driven by an
on/off (Boolean) node, as in ComfyUI's Qwen Image Edit template with its *Enable 4steps
LoRA?* switch, the page offers **Fast** (the side with fewer steps) and **Best quality**
(the other side) and sets that on/off node for each job. The way it is set in your file
is the starting choice. Without such a switch the choice is not shown and the workflow
runs as it is.

**Best quality on another model:** put a second API-format workflow at
`/config/comfyui-workflow-best.json` (or set `COMFYUI_WORKFLOW_BEST`), for example one made
from ComfyUI's *Qwen Image 2.1: Image Edit* template. Then **Best quality** runs that file as
it is, and **Fast** runs the main workflow in its fast mode (or as it is, if it has no
switch). The choice is always shown; the main file's switch, if any, sets the starting
choice, else Fast. The app changes the same few things in it (image, resize, seed, and for
stickers the prompts). For *Text Encode Qwen Image 2.1*, which holds both texts, the
sticker style goes in `prompt` and its "avoid" text in `negative_prompt` (unused at CFG 1);
the app keeps the picture in 32-pixel steps there, as that node rounds to 32. Remove the
file to go back to one workflow.

The page names each choice after the model its workflow loads (from the *Load Diffusion
Model* file name, e.g. **Qwen 2511** and **Qwen 2.1**); when both run the same model,
Best gets **HQ** added (**Qwen 2511 HQ**). Without a model loader it shows **Fast** and
**Best quality**.

AI stickers use the same workflow with the
sticker style put in place of its prompts: the text node feeding the sampler's
*positive* input gets the style's description, the one feeding *negative* gets its
"avoid" text. It sends the framed crop at the photo's own
resolution (shrunk only if larger) and has the model work at about
`COMFYUI_MEGAPIXELS` (default 1.0) in the card's shape, e.g. 896×1152 for 1200×1541.
Qwen Image Edit stays faithful to the photo near 1 MP but starts re-composing it when
asked for much more. The result is enlarged slightly to card size and the few extra rows
are trimmed. Results are saved by ComfyUI as the
workflow says, and fetched over its API.

Restoring needs enough free GPU memory for the model; if another program holds the
card, ComfyUI reports out of memory and the app shows that.

## AI with OpenRouter (optional, paid)

Anyone signed in can restore photos and make AI stickers with a paid online model through
their own [OpenRouter](https://openrouter.ai) account, with or without ComfyUI:

1. **Settings** (top right) > paste an OpenRouter API key and press ✓. The app checks it
   with OpenRouter first. It is saved for that account (or browser, without sign-in) and
   kept across restarts and updates.
2. Pick a **Model** there. The list holds OpenRouter's image models that can edit a
   picture, split into open models (public weights, as OpenRouter marks them or as the maker
   publishes them on Hugging Face) and closed ones, most used first by
   OpenRouter's own count; **Other model…** takes any `company/model` name. The suggested default is
   *Nano Banana Pro* (`google/gemini-3-pro-image`), which keeps faces and details faithful
   and takes any photo shape.
3. On the Restore and Stickers tabs, **OpenRouter** is then a choice under **Model**
   (before a key is saved it is shown greyed out with **Add API key**).

Jobs sent to OpenRouter run in their own queue: they never wait for or pause the graphics
card. The photo leaves your server, to OpenRouter and the company that runs the model, and
OpenRouter charges the key's account for each picture. Restores use a built-in "restore,
change nothing" prompt; stickers use the sticker style or polish text, with the "avoid" text
added to it. The result is fitted to the photo's shape (the closest aspect ratio the model
offers, then a centre crop). OpenRouter's errors (wrong key, no credit, spending limit,
refused picture, model gone) are shown on the item in plain words.

**How keys are kept:** encrypted (Fernet: AES with an integrity check) in
`DATA_DIR/keys/<account>.json` (mode 600), under a secret from `PORTRAIT_SECRET_KEY` or, if
that is unset, a random one in `DATA_DIR/keys.secret` (mode 600). Set `PORTRAIT_SECRET_KEY`
to keep the secret out of the data folder, so a backup of the folder holds only scrambled
keys; changing it makes saved keys unreadable (the page asks for them again). The key is
never sent back to the browser; the page shows only its last four characters. **Remove key**
deletes it.

### Freeing the GPU from another service

If a systemd service on the host (for example a local LLM server) holds the GPU, a small
helper container can pause it for the length of a restore. Before each restore the app
checks free GPU memory through ComfyUI. If there isn't enough, it first lets ComfyUI drop
its own cached models; if that's still not enough, the page asks **Pause it during this
restore?** (with an *Always allow* option) before anything is stopped.

Add the helper to the same compose file:

```yaml
  portrait:
    # ...as above, plus:
    environment:
      GPU_HELPER_URL: http://portrait-gpu:9000
    networks: [default, gpu]

  portrait-gpu:
    image: ghcr.io/therepos/portrait:latest
    command: ["python", "-m", "app.broker"]
    user: "0:0"                     # root, to control systemd; no host setup needed
    environment:
      PAUSE_UNITS: llama.service    # comma-separated; only these can be paused
    volumes:
      - /run/dbus/system_bus_socket:/run/dbus/system_bus_socket
    security_opt:
      - apparmor=unconfined         # Docker's default AppArmor profile blocks D-Bus
    networks: [gpu]
    restart: unless-stopped

networks:
  gpu:
    internal: true                  # only the app can reach the helper
```

The helper accepts only *pause* and *resume*, only for `PAUSE_UNITS`, and publishes no
port. Paused services are started again when the restore finishes or fails, after
`PAUSE_MAX_MINUTES` (default 30) if the app never reports back, and when the helper
stops. A service that was already stopped is left stopped. Anything using the service
is cut off while it is paused.

## Develop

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
