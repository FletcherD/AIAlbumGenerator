#!/bin/bash
# Copy the covers listed in the manifest from the server to a rented machine, in random order and in
# resumable chunks, so training can start there on whatever has arrived (--only-present).
# Run from a machine that can ssh to both. Writes /workspace/UPLOAD_DONE on the target when finished.
#   scripts/push_covers.sh root@HOST PORT
set -u
TARGET=$1; PORT=$2
SOURCE=media@192.168.1.120
SOURCE_REPO=/media/media/Storage/Media/discogs-gpt2
CHUNK=2000
SSH_TARGET="ssh -o BatchMode=yes -o ServerAliveInterval=30 -p $PORT $TARGET"

IMAGE_DIR=$(ssh -o BatchMode=yes $SOURCE "cd $SOURCE_REPO && ~/.local/bin/uv run python -c 'from albumgen import config; print(config.RAW_IMAGE_DIR)'")
ssh -o BatchMode=yes $SOURCE "cut -d'\"' -f4 $SOURCE_REPO/coverManifest.jsonl | shuf --random-source=<(yes)" > /tmp/push_covers_all.txt
scp -q -o BatchMode=yes -P "$PORT" "$SOURCE:$SOURCE_REPO/coverManifest.jsonl" /tmp/push_covers_manifest.jsonl
scp -q -o BatchMode=yes -P "$PORT" /tmp/push_covers_manifest.jsonl "$TARGET:/workspace/coverManifest.jsonl"
$SSH_TARGET 'mkdir -p /workspace/covers'

while true; do
    $SSH_TARGET 'ls /workspace/covers' | sort > /tmp/push_covers_present.txt
    grep -vxFf /tmp/push_covers_present.txt /tmp/push_covers_all.txt > /tmp/push_covers_missing.txt
    missing=$(wc -l < /tmp/push_covers_missing.txt)
    echo "$(date +%T) $(wc -l < /tmp/push_covers_present.txt) present, $missing to go"
    [ "$missing" -eq 0 ] && break
    head -n $CHUNK /tmp/push_covers_missing.txt | ssh -o BatchMode=yes $SOURCE "tar -C $IMAGE_DIR -cf - -T -" \
        | $SSH_TARGET 'tar -C /workspace/covers -xf -' || { echo "chunk failed, retrying in 30s"; sleep 30; }
done
$SSH_TARGET 'touch /workspace/UPLOAD_DONE'
echo "$(date +%T) upload complete"
