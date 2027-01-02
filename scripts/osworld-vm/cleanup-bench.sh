#!/usr/bin/env bash
# Removes the containers, networks and images of one browser benchmark from the paid VM (KAN-717), by name, so the disk
# does not fill up. Run it after the benchmark, with `if: always()`.
#
#   scripts/osworld-vm/cleanup-bench.sh webarena|vpi-bench|webgames|mind2web|grounding|run-room-live
#
# The names live here, not in the arguments, so no call can name OSWorld's or Windows Agent Arena's images or data. No
# prune of any kind. The VM runs one benchmark at a time, so every match of a name below is from this run or a dead one.
set -euo pipefail

containers=() networks=() volumes=() images=()   # name filters, and repositories for images
case "${1:-}" in
  webarena)
    containers=('^webarena-shopping-admin$')
    images=(am1n3e/webarena-verified-shopping_admin)
    ;;
  vpi-bench)
    # Its image is built with Buildx, whose builder (container, volume with the layers, image) a killed job leaves.
    containers=('^operon-desktop-vpi-' '^buildx_buildkit_')
    networks=('^operon-desktop-vpi-')
    volumes=('buildx_buildkit_')
    images=(operon-linux-desktop moby/buildkit)
    ;;
  webgames | mind2web | grounding | run-room-live)
    echo "$1 makes no containers or images: nothing to remove"
    exit 0
    ;;
  *)
    echo "::error::usage: cleanup-bench.sh webarena|vpi-bench|webgames|mind2web|grounding|run-room-live" >&2
    exit 2
    ;;
esac

# Fails here when Docker cannot be asked: an empty list below must mean "nothing there".
docker version >/dev/null
failed=0
for filter in ${containers[@]+"${containers[@]}"}; do
  found="$(docker ps -a --filter "name=$filter" --format '{{.Names}}')"
  for name in $found; do docker rm -f -v "$name" || failed=1; done
done
for filter in ${networks[@]+"${networks[@]}"}; do
  found="$(docker network ls --filter "name=$filter" --format '{{.Name}}')"
  for name in $found; do docker network rm "$name" || failed=1; done
done
for filter in ${volumes[@]+"${volumes[@]}"}; do
  found="$(docker volume ls -q --filter "name=$filter")"
  for name in $found; do docker volume rm "$name" || failed=1; done
done
for repository in ${images[@]+"${images[@]}"}; do
  found="$(docker image ls -q "$repository" | sort -u)"
  for id in $found; do docker image rm -f "$id" || failed=1; done
done
if [ "$failed" = 1 ]; then
  echo "::error::something of $1 could not be removed (see above)"
  exit 1
fi
echo "Removed what $1 left behind"
