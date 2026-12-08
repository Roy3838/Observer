# Observer cloud box (proof of concept)

A virtual desktop with Observer in MCP mode, Chromium and Claude Code.

```sh
cd cloud
docker compose up --build        # first build is slow (Rust + llama.cpp)
```

1. Open http://localhost:6080/vnc.html: you should see Observer and Chromium.
2. Sign in to Observer there (needed for cloud models and WhatsApp).
3. In another terminal: `docker compose exec box claude`, log in, approve the two MCP servers.

## Check in order

- [ ] Image builds
- [ ] Observer's window renders (not blank)
- [ ] Sign-in completes, and `/mcp` in Claude still connects afterwards and after a restart
- [ ] `capture_screen` returns a real frame of Chromium
- [ ] `click()` from an agent reloads the page (park the cursor on reload with `xdotool mousemove X Y`)
- [ ] `mcp()` from an agent ends `wait_for_agents`
- [ ] WhatsApp arrives

Logins and agents persist in the `home` volume. `docker compose down -v` wipes them.

Always use cloud models here: the box has no GPU.
