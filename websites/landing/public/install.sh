#!/bin/sh
# Install Observer (the desktop app and its `observe` CLI) on macOS or Linux.
#
#   curl -fsSL https://observer-ai.com/install.sh | sh
#
# Settings, as environment variables (put them after the pipe: ... | OBSERVER_NO_START=1 sh):
#   OBSERVER_VERSION=3.3.6       install this release instead of the latest
#   OBSERVER_NO_START=1          don't open Observer when the install finishes
#   OBSERVER_SETUP=1|2|3|0       pick the setup without being asked (1: sign in + local decision
#                                model, 2: sign in + cloud, 3: local, no sign-in; 0: skip setup)
#   OBSERVER_LINUX_FORMAT=...    deb, rpm or appimage (default: picked from your package manager)
#   OBSERVER_REQUIRE_VERIFY=1    Linux: stop instead of warning when minisign isn't installed
#
# On Windows, run this in PowerShell instead:  irm https://observer-ai.com/install.ps1 | iex
#
# Everything runs inside main(), so a download cut off halfway can't run half a script.

main() {
set -eu

REPO_URL="https://github.com/Roy3838/Observer"
# The app updater's minisign public key (plugins.updater.pubkey in app/desktop/tauri.conf.json,
# base64-decoded). Every release asset has a .sig made with its private key.
MINISIGN_PUBKEY="RWTrkg0FtS+HES1ea/pAldt3FiBefN69CTCJ9AgQi7wVUdDdSko9AeN8"
# bundle.macOS.signingIdentity in app/desktop/tauri.conf.json
APPLE_TEAM_ID="55RWNTY4PH"
# The Linux builds come from ubuntu-24.04 runners (.github/workflows/release.yml)
MIN_GLIBC="2.39"

red="" yellow="" bold="" reset=""
if [ -t 2 ]; then
    red=$(printf '\033[31m') yellow=$(printf '\033[33m') bold=$(printf '\033[1m') reset=$(printf '\033[0m')
fi
say() { printf '%s\n' "$*"; }
warn() { printf '%sWarning:%s %s\n' "$yellow" "$reset" "$*" >&2; }
die() { printf '%sError:%s %s\n' "$red" "$reset" "$*" >&2; exit 1; }

# Observer installs for the user running it and asks for sudo itself when a package needs it.
# Under sudo, the CLI and its settings would land in root's home instead of yours.
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ] \
    && [ -z "${OBSERVER_INSTALL_ALLOW_SUDO:-}" ]; then
    die "Don't run this installer with sudo; it asks for sudo itself when it needs it. Re-run it as:
    curl -fsSL https://observer-ai.com/install.sh | sh"
fi

if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL "$1"; }
    fetch_to() { curl -fL --progress-bar -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -qO- "$1"; }
    fetch_to() { wget -q -O "$2" "$1"; }
else
    die "Installing Observer needs curl or wget."
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 130' INT TERM

os=$(uname -s)
arch=$(uname -m)
case "$os" in
    Darwin|Linux) ;;
    MINGW*|MSYS*|CYGWIN*) die "On Windows, run this in PowerShell instead:
    irm https://observer-ai.com/install.ps1 | iex" ;;
    *) die "Observer doesn't support $os." ;;
esac

if [ -n "${OBSERVER_VERSION:-}" ]; then
    version=${OBSERVER_VERSION#v}
else
    version=$(fetch "$REPO_URL/releases/latest/download/latest.json" 2>/dev/null \
        | sed -n 's/^[[:space:]]*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
fi
# Rejects anything that isn't a version, such as an error page
if ! printf '%s' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([-+][0-9A-Za-z.-]+)?$'; then
    die "Couldn't find the latest Observer version. Check your connection to github.com and try again."
fi
base_url="$REPO_URL/releases/download/v$version"

# Run the `observe` bundled with the app to put it on PATH and record where the app is.
setup_cli() {
    observe_bin=$1
    shift
    "$observe_bin" install "$@" || warn "Setting up the observe CLI failed; Observer will retry when you open it."
    observe_cmd=$observe_bin
    # observe install put a copy on the PATH: use that one (the bundled copy may be temporary).
    if [ -x "$HOME/.local/bin/observe" ]; then
        observe_cmd="$HOME/.local/bin/observe"
    fi
}

# Choose how Observer decides what's on screen (`observe setup`): ask when someone is at the
# terminal, take OBSERVER_SETUP when given, and otherwise (an agent running this) print the
# three choices. Skipped when Observer is already set up.
run_setup() {
    [ -n "$observe_cmd" ] || return 0
    if "$observe_cmd" setup --status --json 2>/dev/null | grep -q '"needs_setup":false'; then
        return 0
    fi
    case "${OBSERVER_SETUP:-}" in
        1) flags="--local --login" ;;
        2) flags="--cloud" ;;
        3) flags="--local" ;;
        0|skip) return 0 ;;
        "") flags="" ;;
        *) warn "OBSERVER_SETUP must be 1, 2, 3 or 0; asking instead."; flags="" ;;
    esac
    say ""
    # curl ... | sh leaves stdin on the pipe: read the answer from the terminal.
    # shellcheck disable=SC2086
    if [ -t 2 ] && (: </dev/tty) 2>/dev/null; then
        "$observe_cmd" setup $flags </dev/tty || warn "Setup didn't finish. Run 'observe setup' to try again."
    else
        "$observe_cmd" setup $flags </dev/null || warn "Setup didn't finish. Run 'observe setup' to try again."
    fi
}

start_app() {
    [ -z "${OBSERVER_NO_START:-}" ] || return 0
    if [ "$os" = "Darwin" ]; then
        open "$launch" 2>/dev/null || true
    elif { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; } \
        && ! pgrep -x observer >/dev/null 2>&1 && [ -x "$launch" ]; then
        nohup "$launch" >/dev/null 2>&1 &
    fi
}

###########################################
# macOS
###########################################

install_macos() {
    # A shell running under Rosetta reports x86_64 on Apple Silicon; install the native build.
    if [ "$arch" = "x86_64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = "1" ]; then
        arch="arm64"
    fi
    case "$arch" in
        arm64) asset="Observer_aarch64.app.tar.gz" ;;
        x86_64) asset="Observer_x64.app.tar.gz" ;;
        *) die "Observer doesn't have a macOS build for $arch." ;;
    esac

    say "Downloading Observer $version for macOS ($arch)..."
    fetch_to "$base_url/$asset" "$tmp/$asset" || die "Download failed: $base_url/$asset"
    mkdir "$tmp/app"
    tar -xzf "$tmp/$asset" -C "$tmp/app" || die "The download is damaged; try again."
    app="$tmp/app/Observer.app"
    [ -d "$app" ] || die "The download doesn't contain Observer.app."

    # The code signature covers every file in the bundle, so this also catches a damaged download.
    # Checked before anything is replaced, so a bad download never breaks a working install.
    codesign --verify --deep --strict "$app" 2>/dev/null \
        || die "Observer.app failed its code signature check, so it wasn't installed."
    team=$(codesign -dv "$app" 2>&1 | sed -n 's/^TeamIdentifier=//p')
    [ "$team" = "$APPLE_TEAM_ID" ] \
        || die "Observer.app is signed by an unexpected developer (${team:-none}), so it wasn't installed."

    # Update an install in ~/Applications where it is; otherwise /Applications, or ~/Applications
    # for users who can't write to /Applications.
    if [ -d "$HOME/Applications/Observer.app" ] && [ ! -d "/Applications/Observer.app" ]; then
        dest="$HOME/Applications"
    elif [ -w "/Applications" ]; then
        dest="/Applications"
    else
        dest="$HOME/Applications"
    fi
    mkdir -p "$dest"

    if pgrep -f "Observer.app/Contents/MacOS/" >/dev/null 2>&1; then
        say "Quitting Observer..."
        pkill -f "Observer.app/Contents/MacOS/" 2>/dev/null || true
        sleep 2
    fi

    say "Installing Observer to $dest..."
    rm -rf "$dest/Observer.app"
    mv "$app" "$dest/Observer.app"

    say ""
    setup_cli "$dest/Observer.app/Contents/MacOS/observe"
    launch="$dest/Observer.app"
}

###########################################
# Linux
###########################################

# Checks a download against its .sig with minisign. Without minisign, the only check is curl's,
# which fails on a short download.
verify_signature() {
    file=$1
    if ! command -v minisign >/dev/null 2>&1; then
        if [ -n "${OBSERVER_REQUIRE_VERIFY:-}" ]; then
            die "OBSERVER_REQUIRE_VERIFY is set, but minisign isn't installed to check the download."
        fi
        warn "minisign isn't installed, so the download's signature wasn't checked."
        return 0
    fi
    fetch "$base_url/$(basename "$file").sig" > "$file.sig" \
        || die "Couldn't download the signature for $(basename "$file")."
    # Tauri's .sig files are minisign signatures, base64-encoded once more
    base64 -d < "$file.sig" > "$file.minisig" 2>/dev/null \
        || die "The signature for $(basename "$file") is damaged."
    minisign -Vq -P "$MINISIGN_PUBKEY" -m "$file" -x "$file.minisig" >/dev/null \
        || die "$(basename "$file") failed its signature check, so it wasn't installed."
    say "Signature verified."
}

check_glibc() {
    glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}') || true
    [ -n "$glibc" ] || die "Observer needs glibc $MIN_GLIBC or newer, and this system doesn't use glibc."
    have_major=${glibc%%.*} have_minor=${glibc#*.}
    have_minor=${have_minor%%.*}
    need_major=${MIN_GLIBC%%.*} need_minor=${MIN_GLIBC#*.}
    if [ "$have_major" -lt "$need_major" ] \
        || { [ "$have_major" -eq "$need_major" ] && [ "$have_minor" -lt "$need_minor" ]; }; then
        die "Observer needs glibc $MIN_GLIBC or newer (Ubuntu 24.04, Debian 13, Fedora 40 or later), and this system has $glibc."
    fi
}

install_linux() {
    case "$arch" in
        x86_64|amd64) ;;
        *) die "Observer only has a Linux build for x86_64 so far, not $arch." ;;
    esac
    case "$(uname -r)" in
        *[Mm]icrosoft*|*WSL*) die "This is WSL. Observer needs to see your Windows screen, so install the Windows app from PowerShell:
    irm https://observer-ai.com/install.ps1 | iex" ;;
    esac
    check_glibc

    if [ "$(id -u)" -eq 0 ]; then
        sudo=""
    elif command -v sudo >/dev/null 2>&1; then
        sudo="sudo"
    else
        sudo="none"
    fi

    format=${OBSERVER_LINUX_FORMAT:-}
    if [ -z "$format" ]; then
        if command -v apt-get >/dev/null 2>&1 && command -v dpkg >/dev/null 2>&1; then
            format="deb"
        elif command -v dnf >/dev/null 2>&1 || command -v zypper >/dev/null 2>&1; then
            format="rpm"
        else
            format="appimage"
        fi
        # A system package needs root; without sudo, the AppImage installs into your home.
        if [ "$sudo" = "none" ]; then
            format="appimage"
        fi
    fi
    case "$format" in
        deb) asset="Observer_${version}_amd64.deb" ;;
        rpm) asset="Observer-${version}-1.x86_64.rpm" ;;
        appimage) asset="Observer_${version}_amd64.AppImage" ;;
        *) die "OBSERVER_LINUX_FORMAT must be deb, rpm or appimage, not $format." ;;
    esac
    if [ "$format" != "appimage" ] && [ "$sudo" = "none" ]; then
        die "Installing the $format package needs root, and sudo isn't installed. Re-run as root or with OBSERVER_LINUX_FORMAT=appimage."
    fi

    say "Downloading Observer $version for Linux ($format)..."
    fetch_to "$base_url/$asset" "$tmp/$asset" || die "Download failed: $base_url/$asset"
    verify_signature "$tmp/$asset"

    case "$format" in
        deb|rpm)
            if [ -n "$sudo" ]; then
                say "Installing the $format package (sudo may ask for your password)..."
            fi
            if [ "$format" = "deb" ]; then
                # apt reads local packages as its own _apt user
                chmod 755 "$tmp" && chmod 644 "$tmp/$asset"
                $sudo apt-get install -y "$tmp/$asset" \
                    || { $sudo apt-get update && $sudo apt-get install -y "$tmp/$asset"; } \
                    || die "apt couldn't install Observer."
            elif command -v dnf >/dev/null 2>&1; then
                $sudo dnf install -y "$tmp/$asset" || die "dnf couldn't install Observer."
            else
                $sudo zypper --non-interactive install --allow-unsigned-rpm "$tmp/$asset" \
                    || die "zypper couldn't install Observer."
            fi
            launch="/usr/bin/observer"
            say ""
            setup_cli /usr/bin/observe
            ;;
        appimage)
            install_appimage
            ;;
    esac
}

install_appimage() {
    data="${XDG_DATA_HOME:-$HOME/.local/share}"
    appimage="$data/observer/Observer.AppImage"
    say "Installing Observer to $appimage..."
    mkdir -p "$data/observer" "$data/applications"
    chmod 755 "$tmp/$asset"
    # Replacing a running AppImage is fine: the running copy keeps the old file open.
    mv -f "$tmp/$asset" "$appimage"
    launch="$appimage"

    # Unpack the CLI and an icon without mounting the image, which would need FUSE
    (cd "$tmp" && "$appimage" --appimage-extract 'usr/bin/observe' >/dev/null 2>&1) || true
    (cd "$tmp" && "$appimage" --appimage-extract 'usr/share/icons/hicolor/128x128/apps/*' >/dev/null 2>&1) || true
    icon="observer"
    for png in "$tmp"/squashfs-root/usr/share/icons/hicolor/128x128/apps/*.png; do
        [ -f "$png" ] || continue
        cp "$png" "$data/observer/icon.png"
        icon="$data/observer/icon.png"
        break
    done

    cat > "$data/applications/observer.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Observer
Exec="$appimage" %U
Icon=$icon
Terminal=false
Categories=Utility;
MimeType=x-scheme-handler/observer;
EOF
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$data/applications" >/dev/null 2>&1 || true
    fi
    if command -v xdg-mime >/dev/null 2>&1; then
        xdg-mime default observer.desktop x-scheme-handler/observer >/dev/null 2>&1 || true
    fi

    if ! { ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null; } | grep -q 'libfuse\.so\.2'; then
        warn "AppImages need FUSE 2 to run. Install it with your package manager (Ubuntu: libfuse2t64, Fedora: fuse-libs, Arch: fuse2)."
    fi

    say ""
    if [ -x "$tmp/squashfs-root/usr/bin/observe" ]; then
        setup_cli "$tmp/squashfs-root/usr/bin/observe" --app-path "$appimage"
    else
        say "Open Observer once to set up the observe CLI."
    fi
}

observe_cmd="" launch=""
if [ "$os" = "Darwin" ]; then
    install_macos
else
    install_linux
fi

say ""
say "${bold}✅ Observer $version is installed.${reset}"
run_setup
start_app
}

main "$@"
