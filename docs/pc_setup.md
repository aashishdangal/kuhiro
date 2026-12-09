# Working on this project from a second machine

Two git repositories share one working folder, and a third pile of files belongs
to neither. Set up in that order.

| what | where it lives | how it travels |
|---|---|---|
| code, configs, tests, `paper/` | `kuhiro` (public remote, private repo) | `git clone` |
| `CLAUDE.md`, `log.md`, `.claude/`, `docs/learning/` | `kuhiro-private`, via the separate git dir `.private.git` | `git clone --bare` |
| `.env` (two API keys) | nowhere — never committed | **typed in by hand** |
| `data/` (227 MB) | nowhere — gitignored | **copied by hand** |

## 1. The code

```bash
git clone https://github.com/aashishdangal/kuhiro.git
cd kuhiro
```

## 2. The private notes

**`pgit.sh` cannot do this step**: the script itself lives in `.claude/`, which is
inside the private repo. So the first clone is by hand, once per machine:

```bash
git clone --bare https://github.com/aashishdangal/kuhiro-private.git .private.git
git --git-dir=.private.git --work-tree=. config core.bare false
git --git-dir=.private.git --work-tree=. config status.showUntrackedFiles no
git --git-dir=.private.git --work-tree=. checkout main
```

That drops `CLAUDE.md`, `log.md`, `.claude/` and `docs/learning/` into the folder.
From then on the script exists and the normal commands work:

```bash
bash .claude/pgit.sh pull            # at the start of a session
bash .claude/pgit.sh save "message"  # after changing any private file
bash .claude/pgit.sh status
```

**On Windows this needs Git Bash or WSL**, not PowerShell — `pgit.sh` is a bash
script. Git Bash ships with Git for Windows and is enough.

## 3. Python

```bash
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
python -m pytest -q              # expect 194 passed
```

Python 3.11 or newer. This machine is on 3.13.

## 4. The two API keys

They are in `.env`, which is gitignored and must never be committed. Create it on
the new machine by hand:

```bash
printf 'OPENAQ_API_KEY=...\nMAPILLARY_TOKEN=...\n' > .env
```

Get them from the same accounts as before — **do not** email them to yourself, put
them in a note-syncing app, or paste them into a chat. If that has already
happened, rotate them: both are free to reissue.

## 5. `data/` — the part git will not help with

227 MB, entirely gitignored, and **nothing in it is in either repository**. There
are no handheld photos yet, so nothing is irreplaceable — but two pieces cost
hours to rebuild:

- **`data/raw/mapillary/` (70 MB)** — the cell metadata cache. Re-fetching means
  running `fetch_mapillary` again across every cell. It is resumable, but it is a
  long job and it spends Mapillary API quota.
- **`data/raw/aqms/` (87 MB)** — the station history. The OpenAQ hourly fetch ran
  for about four hours.

And one piece **cannot be re-fetched by any script**:

- **`data/raw/aqms/doenv/*.xlsx` (7.4 MB)** — five workbooks found and downloaded
  by hand from `doenv.gov.np`. If these are lost, they have to be hunted down
  again.

So copy the folder rather than rebuild it. A USB drive, or a single archive:

```bash
# on this machine
tar -czf kuhiro-data.tar.gz data/
# on the new machine, inside the kuhiro folder
tar -xzf kuhiro-data.tar.gz
```

`data/raw/` alone (157 MB) is the true minimum — `data/interim/` and
`data/processed/` are build outputs and can be regenerated from it by re-running
the pipeline. Copying all of `data/` just saves you that step.

**`data/raw/` is append-only on every machine.** Copying it in is fine; editing,
renaming or deleting anything inside it is not, here or there.

## 6. Check it worked

```bash
python -m pytest -q                        # 194 passed
python -m src.ingest.manifest              # schema validates
git log --oneline -1                       # code at the right commit
bash .claude/pgit.sh log --oneline -1      # notes at the right decision
du -sh data                                # ~227M
```

## Keeping two machines in step

- **Start** a session: `git pull` **and** `bash .claude/pgit.sh pull`. Two repos,
  two pulls — forgetting the second means working from a stale `log.md` and
  re-deciding something already settled.
- **End** a session: `git push` **and** `bash .claude/pgit.sh save "..."`.
- **`data/` does not sync.** If one machine fetches new station data, the other
  does not have it. Either re-copy, or treat one machine as the one that fetches
  and the other as the one that writes code and the paper. The second is simpler
  and avoids two divergent copies of an append-only directory.
