# Pi deployment

The Raspberry Pi builds the `thai-ocr` container from this repo with
`deploy/pi/Dockerfile` (runs `python -m server` on 127.0.0.1:7860).
`Dockerfile.dockerignore` keeps `.env` and `data/` out of the image.
The compose service lives in `/mnt/ssd/home-stack/docker-compose.yml` on the Pi.

Update from a dev machine with the `deploy` script (reads `.deploy` at the repo root).
