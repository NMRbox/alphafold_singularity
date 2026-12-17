#!/bin/bash
#
# Builds alphafold3.sif from the official AlphaFold 3 repository, following the upstream instructions
# (https://github.com/google-deepmind/alphafold3/blob/main/docs/installation.md): build the Docker image from
# docker/Dockerfile, then convert it to a Singularity image.
#
# Usage: ./build.sh
#
# The container is for the architecture of the machine this runs on: alphafold3.sif on x86-64, and
# alphafold3_aarch64.sif on ARM (the GH200), so that both can be in the same directory.
#
# Requires docker or podman (set CONTAINER_TOOL to choose) and singularity (or apptainer).
# Docker 23 or newer also needs its buildx plugin (docker-buildx-plugin, or docker-buildx in the Ubuntu repositories).

set -euo pipefail

# The only version that alphafold3.py supports. Check its options and settings against a new version before changing this.
AF3_VERSION=v3.0.5
AF3_REPO=https://github.com/google-deepmind/alphafold3.git
BUILD_DIR=$(cd "$(dirname "$0")" && pwd)
AF3_SRC="$BUILD_DIR/alphafold3_src"
case "$(uname -m)" in
  x86_64) SIF="$BUILD_DIR/alphafold3.sif" ;;
  aarch64 | arm64) SIF="$BUILD_DIR/alphafold3_aarch64.sif" ;;
  *) echo "AlphaFold 3 does not support the architecture $(uname -m)." >&2; exit 1 ;;
esac

# Pick the container build tool
if [[ -z "${CONTAINER_TOOL:-}" ]]; then
  if command -v docker >/dev/null; then
    CONTAINER_TOOL=docker
  elif command -v podman >/dev/null; then
    CONTAINER_TOOL=podman
  else
    echo "Neither docker nor podman was found - one is required to build the AlphaFold 3 image." >&2
    exit 1
  fi
fi
if command -v singularity >/dev/null; then
  SINGULARITY=singularity
elif command -v apptainer >/dev/null; then
  SINGULARITY=apptainer
else
  echo "Neither singularity nor apptainer was found." >&2
  exit 1
fi

# Fetch or update the AlphaFold 3 source
if [[ -d "$AF3_SRC/.git" ]]; then
  echo "Updating AlphaFold 3 source in $AF3_SRC"
  git -C "$AF3_SRC" fetch --tags --force origin
else
  echo "Cloning AlphaFold 3 source into $AF3_SRC"
  git clone "$AF3_REPO" "$AF3_SRC"
fi

git -C "$AF3_SRC" checkout --quiet --detach "$AF3_VERSION"
AF3_COMMIT=$(git -C "$AF3_SRC" rev-parse --short HEAD)
IMAGE_TAG="alphafold3:$AF3_VERSION"
echo "Building AlphaFold 3 $AF3_VERSION ($AF3_COMMIT) as $IMAGE_TAG using $CONTAINER_TOOL"

# Keep the large Singularity cache and temporary files out of /tmp
mkdir -p "$BUILD_DIR/singularity/cache" "$BUILD_DIR/singularity/tmp"
export SINGULARITY_CACHEDIR="$BUILD_DIR/singularity/cache"
export APPTAINER_CACHEDIR="$BUILD_DIR/singularity/cache"
export SINGULARITY_TMPDIR="$BUILD_DIR/singularity/tmp"
export APPTAINER_TMPDIR="$BUILD_DIR/singularity/tmp"

# Build the image from the upstream Dockerfile. The raised file descriptor limit is recommended upstream for
#  RHEL-like systems, and is harmless elsewhere. The Dockerfile needs BuildKit, which Docker doesn't use by default if
#  it's older than version 23 or is missing the buildx plugin (podman ignores the setting).
DOCKER_BUILDKIT=1 "$CONTAINER_TOOL" build --ulimit nofile=65535:65535 -t "$IMAGE_TAG" \
  -f "$AF3_SRC/docker/Dockerfile" "$AF3_SRC"

# Convert the image to a Singularity image via an archive (works with both docker and podman, and doesn't need a
#  local registry). Build to a temporary file so that a failed build doesn't clobber an existing container.
ARCHIVE="$BUILD_DIR/singularity/tmp/alphafold3.tar"
trap 'rm -f "$ARCHIVE"' EXIT
"$CONTAINER_TOOL" save -o "$ARCHIVE" "$IMAGE_TAG"
"$SINGULARITY" build --force "$SIF.tmp" "docker-archive://$ARCHIVE"

# Check that AlphaFold 3 can be imported in the new container, before it replaces the one that jobs use. Singularity may
#  be set up to mount directories that only exist on the machines that run AlphaFold 3, so leave those out where possible
#  (SingularityCE 3.11 or newer, or Apptainer). Where they can't be left out, the container can't be started here, and
#  isn't checked.
if CHECK_OUTPUT=$(env -u SINGULARITY_BIND -u SINGULARITY_BINDPATH -u APPTAINER_BIND -u APPTAINER_BINDPATH \
    "$SINGULARITY" exec --no-mount bind-paths "$SIF.tmp" python -c 'import alphafold3' 2>&1); then
  CHECK_STATUS=0
else
  CHECK_STATUS=$?
fi
if (( CHECK_STATUS != 0 )); then
  grep -v "unknown mount type 'bind-paths'" <<< "$CHECK_OUTPUT" >&2 || true
  if (( CHECK_STATUS == 255 )) && [[ $CHECK_OUTPUT == *"container creation failed"* ]]; then
    echo "Warning: Singularity on this machine could not start the new container, as shown above, so it could not be" \
      "checked. That's expected if it's set up to mount a directory that only exists on the machines that run" \
      "AlphaFold 3." >&2
  else
    echo "The new container did not pass the check above, so it was left as $SIF.tmp" >&2
    exit 1
  fi
fi

mv "$SIF.tmp" "$SIF"
echo "Built $SIF from AlphaFold 3 $AF3_VERSION ($AF3_COMMIT)"
