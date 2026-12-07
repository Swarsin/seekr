# Desktop app — development builds

The desktop app is not released yet. Do not expect a 1.0 installer or a public
download link. The existing 0.3.1 CLI/web installation remains supported; see
[native installation](install-windows-macos.md).

Owner-run `Desktop installers (development)` builds are intended to produce:

| Computer | Artifact |
| --- | --- |
| Windows x64 | NSIS `.exe` or MSI `.msi` |
| Mac with Apple silicon | arm64 `.dmg` |
| Intel Mac | x86_64 `.dmg` |

Do not install an artifact from an untrusted fork or an unverified source.
Signing decisions and measurements are still pending. These instructions
describe the intended acceptance path, not a successful native test result.

## Install and first run

On Windows, open the installer and follow its prompts. On macOS, open the
matching DMG and drag seekr into Applications. The installed app must need no
terminal, Python installation, model cache or first-run download: the sidecar,
embedding model and web UI are bundled. On Windows, seekr uses the Microsoft
Edge WebView2 runtime, which Windows 10 and 11 already include. If it is
missing (for example on an older or customised Windows 10), the installer's
small built-in WebView2 bootstrapper downloads it during installation, so
that case needs an internet connection.

Unsigned development builds may trigger Windows SmartScreen or macOS
Gatekeeper. Verify the build's provenance before choosing Windows **More info →
Run anyway** or macOS **System Settings → Privacy & Security → Open Anyway**.
Do not disable antivirus, remove quarantine recursively or lower system-wide
security settings. OS-specific screenshots still need to be captured from real
builds.

1. Choose your course folder (Browse is available in the app).
2. Review the detected files/modules/weeks, then index. Progress shows actual
   file-processing activity, not a guessed completion percentage.
3. Start searching. Update checks are optional and off by default.

Close hides the search window; the tray/menu-bar icon reopens it. **Quit seekr**
stops an app-owned sidecar. If seekr attached to a CLI-owned service, quitting
the app deliberately leaves that service running.

The default quick-search shortcut is **Ctrl+Shift+Space** on Windows and
**Option+Space** on macOS. Change it in Settings if it conflicts with another
app. Use arrows to select, Enter to preview in the main window,
Ctrl/Command+Enter to open the source file, and Escape to hide quick search.

## Settings and data

The app shares the CLI's configuration and index locations, documented in
[Where files live](install-windows-macos.md#where-files-live). Desktop-only
preferences are stored as `desktop.json` beside the active service config.
Config changes from another client are detected; reload Settings before
retrying a stale edit.

The bundled model is BGE-small with ONNX. A shared config naming another
embedding model/backend is refused instead of silently misidentifying its
vectors. Use a matching CLI-owned service for a custom model.

No telemetry is implemented. Without update opt-in, the app must make no
external network requests. Signed updates additionally need the owner's public
key in the build; unsigned update installation cannot be enabled.

## Troubleshooting and uninstalling

Startup failure opens a visible error page with **Copy diagnostics**. The
diagnostics exclude tokens, raw service output and document contents. Settings
also provides safe diagnostics. Report the platform, architecture and observed
error, not your discovery file or its token.

To uninstall, first Quit seekr. Use Windows Installed apps, or move seekr from
Applications to the Trash on macOS. Removing the app does not delete your
course files, shared config or search index. Disable **Start at login** before
removing a development build.
