# AIAlbumGenerator

Generates imaginary music albums (artist, title, genre, year, track listing) with a fine-tuned
language model, renders cover art with a Stable Diffusion LoRA trained on Discogs covers, and
tweets the result: https://x.com/postlyinterntnl

```bash
uv sync
uv run python -m albumgen.generate --dry-run   # generate an album without tweeting it
```

`CLAUDE.md` describes the structure, data and commands. `docs/blogpost.txt` tells the story.
