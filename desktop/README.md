# Desktop development

`src-tauri/` contains the Tauri v2 shell; `core/` contains testable lifecycle,
loopback transport and settings code. Version matches the Python package
(**0.3.1**). This development implementation is not an accepted/released
desktop app.

Core verification (offline; no toolchain or dependency installation):

```text
cargo test --offline --manifest-path desktop/core/Cargo.toml
cargo fmt --manifest-path desktop/core/Cargo.toml --check
cargo clippy --offline --manifest-path desktop/core/Cargo.toml -- -D warnings
cargo test --offline --manifest-path desktop/src-tauri/Cargo.toml
cargo fmt --manifest-path desktop/src-tauri/Cargo.toml --check
cargo clippy --offline --manifest-path desktop/src-tauri/Cargo.toml -- -D warnings
```

The lifecycle core validates handshake shape, version, port, token and owned
child PID before accepting a service. Because development shares the released
package version (0.3.1), attachment also checks for desktop API support; a
service from the 0.3.1 PyPI release, which lacks that API, is refused with a
clear message.
A CLI-owned service has no child handle, so app cleanup cannot stop or kill it. Owned processes use EOF,
bounded waiting and a kill fallback. Raw startup stdout/stderr are never copied
to diagnostics. Restart eligibility is bounded to three attempts per 60 seconds.
Settings default to no update checks and no autostart. Update eligibility is a
pure function; the core itself has no networking beyond fixed loopback calls.

With a real owner-supplied public key compiled as `SEEKR_UPDATER_PUBLIC_KEY`,
the shell enables signed checks only after opt-in. Failed background attempts
are rate limited to once per 24 hours. Without a key the updater plugin is not
initialized and the update control reports that signed updates are not
configured. Installation is a separate command with native confirmation; a
check alone never downloads an update or restarts the app. No private key is
read by application code.

The webview shell must constrain custom commands to the exact service origin,
not a wildcard localhost port. Declare application commands in
`tauri_build::AppManifest::commands` so they are capability-controlled.
Keep browser authentication checks unchanged. Settings belong in seekr's shared
config directory, not a second app-specific profile.

## Build prerequisites

The shell requires Rust **1.94+** (the locked `tauri-plugin-dialog` and
`tauri-plugin-fs` releases need it; `desktop/core` alone builds on 1.90), the
Tauri v2 CLI and the host's native webview/build dependencies. No
Node/frontend framework build is needed.
See `packaging/README.md` for freezing the sidecar first. Then:

Note: `cargo build`/`cargo test` for `src-tauri` resolves the bundle resource
`../../dist/seekr-sidecar/`; build the frozen sidecar first, or create a
temporary empty `dist/seekr-sidecar/` placeholder for compile-only checks, and
never ship that placeholder.

```text
python packaging/make_icons.py
cd desktop
cargo tauri build
```

The generated icons are ignored build inputs. `desktop.yml` is a manual-only
workflow for Windows x64 and separate macOS arm64/x86_64 installers; it publishes
no release. The macOS Python is uv-managed to retain SQLite extension loading.
Windows 10 and 11 already include the WebView2 runtime, so the Windows
installers embed only Microsoft's small WebView2 bootstrapper
(`webviewInstallMode: embedBootstrapper`) as a fallback. On a machine without
WebView2, the bootstrapper downloads it during installation, which needs an
internet connection. Each installer is gated at 500 MB; <=300 MB is the target.

`desktop/core/Cargo.lock` and `desktop/src-tauri/Cargo.lock` are committed so
builds resolve the same crates. Update them deliberately (`cargo update`) and
re-check the minimum Rust version when you do. Native behavior, installer
measurements, signing and the hallway test remain acceptance gates.
