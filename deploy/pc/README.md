# The analysis on your own PC, with Docker

This runs the owner's pages and the whole video analysis on one machine. The pages have no login, so they open on
that machine only. The club's site is a separate, small server ([../README.md](../README.md)).

Made for 64-bit Intel or AMD Linux (`linux/amd64`) with an NVIDIA card, driver 580 or newer. The CUDA 13.0
libraries are inside the image. You need Docker with Compose and Buildx, NVIDIA's
[container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and Git.

## First time

1. Get the code (the repo is private: GitHub asks you to sign in):

       git clone -b release https://github.com/KhangNguyen136/Goodminton.git
       cd Goodminton

2. Copy the zip with the shuttle model and the games to the machine, and unzip it in the `Goodminton` folder. It
   fills `cv/weights` and `api/data`. It is private: the players' pictures are in it. It is made on the old
   machine, from `cv/`, with `uv run python -m cli assets-pack --only weights --only games`.

3. Settings. Change `PORT` in `.env` if 8000 is taken:

       cd deploy/pc
       cp .env.example .env

4. Build and start. The first time downloads several GB:

       docker compose up -d --build

5. Check. The first command must say `tracknet weights  True`; the second does a sum on the card and must print
   `tensor(9., device='cuda:0')`:

       docker compose exec -w /app/cv analysis uv run python -m cli doctor
       docker compose exec -w /app/cv analysis uv run python -c "import torch; print(torch.ones(9, device='cuda').sum())"

6. Open http://localhost:8000 (your `PORT`). From another computer, first run
   `ssh -L 8000:localhost:8000 USER@MACHINE`, then open the same address there.

## A new video

Add it on the page: a YouTube link, or a file. Find the games, check the court and the players, press Process. A
restart stops the job, and you start it again on the page.

## Day to day, from `deploy/pc`

- New code: `git pull`, then `docker compose up -d --build`. Your data stays.
- What it is doing: `docker compose logs -f`. The graphics card: `nvidia-smi`.
- Stop: `docker compose down` (with `-v` the downloaded models go too, about 0.7 GB).
- Free disk after updates: `docker image prune`.
- Your data is in `api/data`. Back up that folder. Files the analysis writes there belong to root.

## If something is wrong

- "TrackNet_best.pt missing": step 2 did not put `cv/weights/tracknetv3` in the right place.
- The sum on the card fails: `docker run --rm --gpus all ubuntu nvidia-smi` must show the card. If not, set up the
  container toolkit: `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
- YouTube refuses the link (it is asked four times): try again later, or download the video yourself and add it as
  a file.
- No NVIDIA card: delete the `deploy:` block in `compose.yml` and the `SHUTTLE_DEVICE` line in `.env`. On a CPU,
  count on 2 to 3 hours for a 10-minute game.
