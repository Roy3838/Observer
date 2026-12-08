# Observer cloud box: a virtual desktop with Observer (MCP mode), Chromium, Claude Code and noVNC.
# Build context is the repo root (see docker-compose.yml).

# ---- build Observer from this checkout ------------------------------------------------------
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake clang libclang-dev pkg-config curl ca-certificates git file patchelf \
    libssl-dev libglib2.0-dev libgtk-3-dev libwebkit2gtk-4.1-dev libayatana-appindicator3-dev \
    librsvg2-dev libpipewire-0.3-dev libgbm-dev libegl-dev libwayland-dev libxdo-dev \
    libxcb1-dev libxrandr-dev libdbus-1-dev libasound2-dev
COPY --from=node:24-bookworm /usr/local /usr/local
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH \
    CMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE \
    NODE_OPTIONS=--max-old-space-size=6144
RUN npm install -g pnpm@10.5.2 @tauri-apps/cli@2

WORKDIR /src
COPY . .
RUN cd app && pnpm install --frozen-lockfile && pnpm build
RUN cargo build --release --manifest-path cli/Cargo.toml \
    && mkdir -p app/desktop/binaries \
    && cp cli/target/release/observe app/desktop/binaries/observe-$(rustc -vV | sed -n 's/host: //p')
# No updater artifacts: they need the release signing key.
RUN cd app/desktop && tauri build --bundles deb --config '{"bundle":{"createUpdaterArtifacts":false}}'

# ---- runtime --------------------------------------------------------------------------------
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl xvfb x11vnc novnc websockify openbox xdotool supervisor dbus-x11 xdg-utils \
    libpipewire-0.3-0t64 libgbm1 libegl1 libwayland-client0 libxdo3 libayatana-appindicator3-1 \
    fonts-noto-core fonts-noto-color-emoji
COPY --from=node:24-bookworm /usr/local /usr/local
RUN npm install -g @anthropic-ai/claude-code chrome-devtools-mcp playwright

# Playwright's Chromium: works on amd64 and arm64 (Ubuntu's own is a snap).
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/browsers
RUN playwright install --with-deps chromium \
    && ln -s "$(find /opt/browsers -type f -name chrome -path '*chromium-*' | head -1)" /usr/local/bin/chromium

COPY --from=build /src/app/desktop/target/release/bundle/deb/*.deb /tmp/observer.deb
RUN apt-get install -y /tmp/observer.deb \
    && pkg=$(dpkg-deb -f /tmp/observer.deb Package) \
    && ln -s "$(dpkg -L $pkg | grep '^/usr/bin/' | grep -v '/observe$' | head -1)" /usr/local/bin/observer-app \
    && rm /tmp/observer.deb

RUN useradd -m -s /bin/bash observer
COPY cloud/supervisord.conf /etc/supervisord.conf
COPY cloud/mcp.json /workspace/.mcp.json
RUN chown -R observer:observer /workspace

USER observer
WORKDIR /workspace
ENV HOME=/home/observer DISPLAY=:99 \
    WEBKIT_DISABLE_DMABUF_RENDERER=1 WEBKIT_DISABLE_COMPOSITING_MODE=1 \
    MCP_TOOL_TIMEOUT=86400000
EXPOSE 6080
CMD ["supervisord", "-c", "/etc/supervisord.conf"]
