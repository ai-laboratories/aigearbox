#!/bin/sh
set -eu

IMAGE="${AIGEARBOX_IMAGE:-ghcr.io/ai-laboratories/aigearbox:latest}"
PORT="${AIGEARBOX_PORT:-3067}"
BIND="${AIGEARBOX_BIND:-127.0.0.1}"
NAME=aigearbox
VOLUME=aigearbox-models
LEAST_DRIVER=580

say() { printf '%s\n' "AIGearbox: $*"; }
fail() { printf '%s\n' "AIGearbox: $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    have sudo || fail "run this as root, or install sudo"
    SUDO="sudo"
fi

usage() {
    cat <<EOF
AIGearbox installer for Linux: the engine's container as a service on $BIND:$PORT.

  curl -fsSL https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.sh | sh
  curl -fsSL https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.sh | sh -s -- --uninstall [--purge]

Environment: AIGEARBOX_PORT (3067), AIGEARBOX_BIND (127.0.0.1), AIGEARBOX_RUNTIME (docker or podman), AIGEARBOX_IMAGE.
EOF
}

UNINSTALL=0
PURGE=0
for a in "$@"; do
    case "$a" in
        --uninstall) UNINSTALL=1 ;;
        --purge) PURGE=1 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "unknown option $a (--help lists them)" ;;
    esac
done

[ "$(uname -s)" = Linux ] || fail "this installer is for Linux; on Windows use install.ps1"
[ "$(uname -m)" = x86_64 ] || fail "AIGearbox's image is built for x86_64 (this machine is $(uname -m))"

pick_runtime() {
    case "${AIGEARBOX_RUNTIME:-}" in
        docker|podman) RT="$AIGEARBOX_RUNTIME"; return ;;
        "") ;;
        *) fail "AIGEARBOX_RUNTIME is docker or podman" ;;
    esac
    if have docker; then RT=docker
    elif have podman; then RT=podman
    else RT=""; fi
}

run_rt() { $SUDO "$RT" "$@"; }

remove_container() {
    run_rt rm -f "$NAME" >/dev/null 2>&1 || true
    if [ -f /etc/systemd/system/aigearbox.service ]; then
        $SUDO systemctl disable --now aigearbox.service >/dev/null 2>&1 || true
        $SUDO rm -f /etc/systemd/system/aigearbox.service
        $SUDO systemctl daemon-reload >/dev/null 2>&1 || true
    fi
}

if [ "$UNINSTALL" = 1 ]; then
    pick_runtime
    [ -n "$RT" ] || fail "neither Docker nor Podman is here, so AIGearbox is not installed"
    remove_container
    $SUDO rm -f /usr/local/bin/aigearbox
    if [ "$PURGE" = 1 ]; then
        run_rt volume rm "$VOLUME" >/dev/null 2>&1 || true
        run_rt rmi "$IMAGE" >/dev/null 2>&1 || true
        say "removed, its models and its image too"
    else
        say "removed; its models are kept in the volume $VOLUME (--purge removes them)"
    fi
    exit 0
fi

have curl || fail "curl is needed"
[ -x /usr/lib/wsl/lib/nvidia-smi ] && PATH="$PATH:/usr/lib/wsl/lib"
if ! have nvidia-smi; then
    fail "no NVIDIA driver found (nvidia-smi). AIGearbox runs on an NVIDIA graphics card: install its driver, $LEAST_DRIVER or newer, then run this again"
fi
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
CARD="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
[ -n "$DRIVER" ] || fail "the NVIDIA driver does not answer (nvidia-smi); check the card and its driver, then run this again"
[ "${DRIVER%%.*}" -ge "$LEAST_DRIVER" ] 2>/dev/null || fail "the NVIDIA driver is $DRIVER; AIGearbox needs $LEAST_DRIVER or newer (CUDA 13)"
say "graphics card: $CARD, driver $DRIVER"

pick_runtime
if [ -z "$RT" ]; then
    say "installing Docker"
    curl -fsSL https://get.docker.com | $SUDO sh
    RT=docker
fi
if [ "$RT" = docker ]; then
    if ! $SUDO docker info >/dev/null 2>&1; then
        if have systemctl && [ -d /run/systemd/system ]; then $SUDO systemctl enable --now docker >/dev/null 2>&1 || true
        else $SUDO service docker start >/dev/null 2>&1 || true; fi
        sleep 2
        $SUDO docker info >/dev/null 2>&1 || fail "Docker does not answer; start it, then run this again"
    fi
fi
say "container runtime: $RT"

install_toolkit() {
    if have nvidia-ctk; then return; fi
    say "installing NVIDIA's container toolkit"
    if have apt-get; then
        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | $SUDO gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
        curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
            | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
            | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
        $SUDO apt-get update -qq
        $SUDO apt-get install -y -qq nvidia-container-toolkit >/dev/null
    elif have dnf || have yum; then
        curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
            | $SUDO tee /etc/yum.repos.d/nvidia-container-toolkit.repo >/dev/null
        if have dnf; then $SUDO dnf install -y -q nvidia-container-toolkit; else $SUDO yum install -y -q nvidia-container-toolkit; fi
    elif have zypper; then
        $SUDO zypper --non-interactive ar https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo >/dev/null 2>&1 || true
        $SUDO zypper --non-interactive --gpg-auto-import-keys install -y nvidia-container-toolkit >/dev/null
    else
        fail "install NVIDIA's container toolkit for this distribution (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), then run this again"
    fi
}

if [ "$RT" = docker ]; then
    GPU="--gpus all"
    if ! $SUDO docker info 2>/dev/null | grep -qi nvidia; then
        install_toolkit
        $SUDO nvidia-ctk runtime configure --runtime=docker >/dev/null
        if have systemctl && [ -d /run/systemd/system ]; then $SUDO systemctl restart docker
        else $SUDO service docker restart >/dev/null; fi
        sleep 3
    fi
else
    GPU="--device nvidia.com/gpu=all"
    if [ ! -e /etc/cdi/nvidia.yaml ] && [ ! -e /etc/cdi/nvidia.json ] && [ ! -e /var/run/cdi/nvidia.yaml ]; then
        install_toolkit
        $SUDO mkdir -p /etc/cdi
        $SUDO nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml >/dev/null
    fi
fi

say "fetching the engine ($IMAGE, about 7 GB the first time)"
run_rt pull "$IMAGE" >/dev/null
run_rt run --rm $GPU --entrypoint /opt/aigearbox/aigearbox "$IMAGE" --version >/dev/null 2>&1 \
    || fail "the engine's container cannot reach the graphics card; check NVIDIA's container toolkit ($RT), then run this again"

remove_container
run_rt run -d --name "$NAME" --restart unless-stopped $GPU -p "$BIND:$PORT:3067" -v "$VOLUME:/models" "$IMAGE" >/dev/null
if [ "$RT" = podman ] && have systemctl && [ -d /run/systemd/system ]; then
    $SUDO tee /etc/systemd/system/aigearbox.service >/dev/null <<EOF
[Unit]
Description=AIGearbox
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/usr/bin/env podman start -a $NAME
ExecStop=/usr/bin/env podman stop -t 10 $NAME
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
    $SUDO systemctl daemon-reload
    $SUDO systemctl enable aigearbox.service >/dev/null 2>&1
fi

$SUDO tee /usr/local/bin/aigearbox >/dev/null <<EOF
#!/bin/sh
if [ "\$(id -u)" -ne 0 ] && ! $RT ps >/dev/null 2>&1; then exec sudo $RT exec -i $NAME /opt/aigearbox/aigearbox "\$@"; fi
exec $RT exec -i $NAME /opt/aigearbox/aigearbox "\$@"
EOF
$SUDO chmod 755 /usr/local/bin/aigearbox

i=0
until curl -fsS -m 3 "http://127.0.0.1:$PORT/readyz" >/dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -le 60 ] || fail "the engine did not answer on port $PORT within two minutes ($RT logs $NAME says why)"
    sleep 2
done

[ -n "${AIGEARBOX_WINDOWS:-}" ] && exit 0

cat <<EOF

AIGearbox is running on http://$BIND:$PORT (OpenAI-compatible API at http://127.0.0.1:$PORT/v1), and starts again with the computer.

  aigearbox suggest main                                         the models that fit this machine
  aigearbox pull hf ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M       fetch one
  aigearbox licence accept hf.co/ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M
  aigearbox run hf.co/ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M     talk with it
  aigearbox help                                                 every command

EOF
