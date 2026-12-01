# VORTEX Remotion Renderer

Standalone cloud service for code-authored motion graphics. It renders a declarative scene specification with Remotion/React and encodes MP4 with FFmpeg. It does not call text-to-video services.

## Deploy on Render

Create a separate Web Service from this repository and set **Root Directory** to `remotion-renderer`, Runtime to Node, Build Command `npm install && npx remotion browser ensure`, Start Command `npm start`. Start on the Free plan for a smoke test; rendering may exceed its memory/time limits. For reliable 720p/1080p renders, use a service size with sufficient RAM. Add environment variable `RENDER_API_KEY` with a long random secret. Keep the existing VORTEX service unchanged.

## API

`GET /health`

`POST /render` with `Authorization: Bearer YOUR_RENDER_API_KEY` and JSON:

`{"title":"THE LAST HUMAN","durationSeconds":15,"aspectRatio":"9:16","scenes":[{"text":"The last human stands alone","subtitle":"A silent world","color":"#7c3aed"},{"text":"A light returns to the sky","color":"#06b6d4","shape":"square"}]}`

Returns an MP4 binary response. Maximum 30 seconds, 12 scenes, one render at a time. This starter renderer intentionally accepts scene data rather than arbitrary executable source code.
