#!/usr/bin/env bash
# Qdrant without Docker or root (P0.5), for ecetesla4 and similar shared servers.
#
#   bash scripts/start_qdrant.sh            # foreground: run it inside tmux
#
# Downloads the pinned release once into ~/opt/qdrant-<version>/ and serves on port 6333.
# Storage goes to vector.storage_root in configs/base.yaml (/tmp/$USER/qdrant_storage):
# Qdrant does not work on NFS, and home directories there are NFS. /tmp is wiped on reboot;
# rebuild the vector index with `ragrouter e1 --pipelines vector` (minutes, on CPU).
set -euo pipefail

VERSION="${QDRANT_VERSION:-v1.20.0}"   # keep in step with docker-compose.yml
STORAGE="${QDRANT_STORAGE:-/tmp/$USER/qdrant_storage}"
DIR="$HOME/opt/qdrant-$VERSION"
ASSET="qdrant-x86_64-unknown-linux-musl.tar.gz"   # static build: no system libraries needed

if [[ ! -x "$DIR/qdrant" ]]; then
  mkdir -p "$DIR"
  echo "downloading Qdrant $VERSION ..."
  curl -fL --retry 3 -o "$DIR/$ASSET" "https://github.com/qdrant/qdrant/releases/download/$VERSION/$ASSET"
  tar -xzf "$DIR/$ASSET" -C "$DIR"
  rm -f "$DIR/$ASSET"
fi

[[ "${QDRANT_DOWNLOAD_ONLY:-0}" == "1" ]] && { echo "Qdrant $VERSION ready in $DIR"; exit 0; }   # v2 setup

mkdir -p "$STORAGE" "$STORAGE/../qdrant_snapshots"
cd "$STORAGE/.."   # Qdrant writes a few working files next to where it starts
export QDRANT__STORAGE__STORAGE_PATH="$STORAGE"
export QDRANT__STORAGE__SNAPSHOTS_PATH="$STORAGE/../qdrant_snapshots"
export QDRANT__SERVICE__HOST=127.0.0.1   # this machine only: the API has no password
export QDRANT__SERVICE__HTTP_PORT=6333
export QDRANT__SERVICE__GRPC_PORT=6334
export QDRANT__TELEMETRY_DISABLED=true
echo "Qdrant $VERSION, storage $STORAGE"
exec "$DIR/qdrant"
