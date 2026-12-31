## Usage

Restores, frames and turns photos into WhatsApp stickers, from a browser, as one Docker container.

## Structure

```
portrait
├── AGENTS.md
├── CLAUDE.md
├── .github
│   └── workflows
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── app
└── tests
```

- **AGENTS.md** - how the app is built and the rules it follows.
- **workflows** - on every change to `main`, GitHub tests the app and publishes `ghcr.io/therepos/portrait:latest`.
- **docker-compose.yml** - a sample stack: the page opens at `http://<host-ip>:8080`.
- **app** - the web app and the GPU helper, both in the one image.

## App

```
Portrait
├── Restore
├── Frame
├── Stickers
└── Settings
    ├── Account
    ├── OpenRouter
    └── History
```

- **Restore** - one photo at a time; it keeps running when the page is closed.
- **Stickers** - kept until deleted, whatever the time set under History.
- **Account** - a password changed here replaces `AUTH_PASSWORD` and signs out every other browser.
- **OpenRouter** - each person's own paid key: the photo leaves the server and every picture is charged to that key.
- **History** - restored and framed photos are deleted after 7 days unless another time is picked here.

## Folders

```
container
├── /data
│   ├── password
│   ├── keys
│   └── keys.secret
├── /output
│   └── stickers
└── /config
    ├── comfyui-workflow.json
    └── comfyui-workflow-best.json
```

- **data** - history, the queue and saved keys: mount it, or an update loses them.
  - **password** - forgot it? Delete this file and sign in with `AUTH_PASSWORD` again.
  - **keys.secret** - unlocks the saved OpenRouter keys; without it they must be entered again.
- **output** - where Save to folder writes (`SAVE_DIR`), never over an existing file; user 1000 must be able to write to it.
- **comfyui-workflow.json** - the restore workflow, exported from ComfyUI with Export (API); its prompt and models are used as they are.
- **comfyui-workflow-best.json** - optional second workflow that Best quality runs instead.

## Variables

```
docker-compose.yml
├── AUTH_PASSWORD
├── ALLOW_NO_LOGIN
├── PORTRAIT_SECRET_KEY
├── COMFYUI_URL
└── GPU_HELPER_URL
```

- **AUTH_PASSWORD** - the sign-in, with `AUTH_USERNAME`; without both the app shows only a Setup needed page.
- **ALLOW_NO_LOGIN** - set to `true`, the app is open to anyone who can reach it, and history is kept per browser.
- **PORTRAIT_SECRET_KEY** - keeps the secret out of `/data`; changing it makes saved OpenRouter keys unreadable.
- **COMFYUI_URL** - switches on AI through ComfyUI, e.g. `http://comfyui:8188`.
- **GPU_HELPER_URL** - the helper that pauses the services in its `PAUSE_UNITS` during a restore; whatever uses them is cut off.

## References

- [OpenRouter](https://openrouter.ai)
- [YuNet face detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
