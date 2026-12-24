# The club site on Fly.io (Singapore)

The public pages only (`api/club_site.py`). Videos stay on YouTube; analysis stays on this Mac.
All commands run from the repo root.

## Before the first time

- Finish the checklist in docs/PLAN.md, "Next: deploy for the club" (players agreed, YouTube titles).
- This is a work computer? Check that company rules allow the fly CLI and a personal project.

## First time

1. Create an account at https://fly.io and add a card (without one, machines stop after 5 minutes).
2. `brew install flyctl`, then `fly auth login`.
3. In `deploy/fly.toml` set `app` to a unique name. Then, with the same name:

       fly apps create NAME
       fly volumes create club_data -a NAME --region sin --size 1 --snapshot-retention 14

   Fly warns that one volume is not redundant. That is expected: answer yes.
4. Secrets. They go to Fly only, never into a file in the repo. Choose a member code of at
   least 10 characters:

       read -s "CODE?Member code: "
       printf 'SITE_MEMBER_CODE=%s\nSITE_SECRET=%s\n' "$CODE" "$(openssl rand -hex 32)" |
         fly secrets import -c deploy/fly.toml
       unset CODE

5. Deploy (one machine):

       fly deploy . -c deploy/fly.toml --ha=false

6. Send the games (look at the list first):

       python3 deploy/sync.py push RECORDING_ID --dry-run
       python3 deploy/sync.py push RECORDING_ID

   Only some games: add `--games 1`. The others are not on the site until you push them.

7. Check: `https://NAME.fly.dev/healthz` says ok. On a phone open the site, open a report, play
   the video, sign in with the member code and make one correction. Then
   `fly apps restart NAME` and see that the correction is still there.

## Day to day

- New code: `fly deploy . -c deploy/fly.toml --ha=false`.
- New or re-processed games: `pull` first, then `push RECORDING_ID`.
- After the first push of a game, correct it **on the site**. `push` never changes the site's
  corrections, so corrections made later on the Mac stay on the Mac.
- New member code: repeat step 4. Everyone has to sign in again.
- Logs: `fly logs -c deploy/fly.toml`.

## Pull corrections, votes and YouTube requests

    python3 deploy/sync.py pull

It saves a dated copy in `deploy/backups/` (not in git), then updates `api/data`. If a local file
has entries the site does not (for example after someone pressed Undo on a correction that came
from the Mac), it keeps yours and saves the site's next to it as `*.server.json`. To accept the
site's: `mv edits.server.json edits.json` in that game folder.

## Backup

- Run `pull` every week, and before every deploy.
- Fly also snapshots the disk daily and keeps 14 days. Restore:
  `fly volumes list -a NAME`, `fly volumes snapshots list VOLUME_ID`, then
  `fly volumes create club_data --snapshot-id SNAPSHOT_ID -s 1 -r sin -a NAME` (remove the old
  machine and volume so the new one is used).

## Roll back

    fly releases -c deploy/fly.toml --image
    fly deploy -c deploy/fly.toml --image IMAGE_OF_THE_GOOD_RELEASE --ha=false

This changes the code only, not the data.

## Take it down

- For a while: `fly scale count 0 -c deploy/fly.toml` (the disk stays and is still billed).
  Bring it back with the deploy command.
- For good: `pull`, then `fly apps destroy NAME` (deletes the disk and its data).

## Cost

About US$5 a month at most: a 512 MB machine (US$3.69 in the cheapest region, Singapore costs
more) and a 1 GB disk (US$0.15). With a card, Fly's free plan includes US$5 of use each month, so
the bill may be zero. Going over US$5 moves the account to pay-as-you-go for the whole month.
Check the Fly dashboard after the first week.
