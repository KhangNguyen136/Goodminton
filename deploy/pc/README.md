# The analysis on your own PC, with Docker

This runs the owner's pages and the whole video analysis on one PC. Windows, Linux or an Intel Mac. It opens on
that PC only, because these pages have no login. The club's site is a separate, small server
([../README.md](../README.md)).

You need: Docker Desktop (on Linux: Docker with the compose plugin), Git, about 25 GB of free disk and 16 GB
of memory. An NVIDIA card is optional and makes it much faster.

## Ubuntu: install Docker first

    sudo apt update && sudo apt install -y git docker.io docker-compose-v2 docker-buildx
    sudo usermod -aG docker $USER      # then log out and in again

With an NVIDIA card (`nvidia-smi` must show it), also install NVIDIA's container toolkit:
https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html, then:

    sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker

The files the analysis writes in `api/data` belong to root: use `sudo` to move or delete them.
No screen on that PC? From another computer: `ssh -L 8000:localhost:8000 USER@PC`, then open
http://localhost:8000 there.

## First time

1. Get the code: `git clone https://github.com/KhangNguyen136/Goodminton.git`, then `cd Goodminton`.
   The repo is private, so it asks you to sign in to GitHub.
2. Copy `shuttle-assets.zip` to the PC (USB drive or a private folder) and unzip it **into the `Goodminton`
   folder**. It holds the shuttle model (`cv/weights`) and the games with their corrections (`api/data`), and it
   is private: the players' pictures are in it. It is made on the old machine, from `cv/`:

       uv run python -m cli assets-pack --only weights --only games

3. Build and start. The first time takes a while, it downloads several GB:

       docker compose -f deploy/pc/compose.yaml up -d --build

   With an NVIDIA card (no CUDA install needed; Ubuntu needs the toolkit above):

       docker compose -f deploy/pc/compose.yaml -f deploy/pc/gpu.yaml up -d --build

4. Check that the models and the card are found. `device` says `cuda` or `cpu`:

       docker compose -f deploy/pc/compose.yaml exec -w /app/cv analysis uv run python -m cli doctor

5. Open http://localhost:8000.

## A new video

Add it on the page: a YouTube link, or a file. Find the games, check the court and the players, press Process.
Keep the PC awake until it is done; a restart stops the job, and you start it again on the page.

How long: without an NVIDIA card, count on about 16 seconds of work per second of video, so 2 to 3 hours for a
10-minute game (measured on 4 cores of an M1 Mac, on an 8-second clip; not yet on a PC). Most of it is finding
the shuttle, which is the part a card speeds up most.

## Day to day

Use the same `-f` files in every command.

- New code: `git pull`, then the `up` command again. Your data stays.
- What it is doing: `docker compose -f deploy/pc/compose.yaml logs -f`
- Stop: `docker compose -f deploy/pc/compose.yaml down` (never add `-v` unless you want the downloaded models
  gone too).
- Your data is in `api/data` in the `Goodminton` folder. Back up that folder.
- On Windows it is faster when the `Goodminton` folder is inside WSL, not on `C:`.

## If something is wrong

- "TrackNet_best.pt missing": step 2 did not put `cv/weights/tracknetv3` in the right place.
- It stops without a message: Docker has too little memory. Docker Desktop > Settings > Resources, or
  `.wslconfig` on Windows.
- YouTube refuses the link (it is asked four times): try again later, or download the video yourself and add it as a file.
