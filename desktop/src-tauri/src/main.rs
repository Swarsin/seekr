#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use seekr_desktop_core::{
    service::{tray_status, ServiceEndpoint},
    settings::{self, DesktopSettings},
    sidecar::{RestartPolicy, Sidecar},
};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_autostart::ManagerExt;
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

struct Runtime {
    inner: Mutex<Inner>,
    exiting: AtomicBool,
}

#[derive(Default)]
struct Inner {
    child: Option<Sidecar>,
    endpoint: Option<ServiceEndpoint>,
    generation: u64,
    error: Option<String>,
    settings_dir: Option<PathBuf>,
    settings: DesktopSettings,
    shortcut_error: bool,
    pending_update: Option<tauri_plugin_updater::Update>,
    main_ready: bool,
    quick_ready: bool,
}

fn window(app: &tauri::AppHandle, kind: &str) -> Option<WebviewWindow> {
    let generation = app.state::<Runtime>().inner.lock().ok()?.generation;
    app.get_webview_window(&format!("{kind}-{generation}"))
}

fn show_main(app: &tauri::AppHandle, settings: bool) {
    if let Some(main) = window(app, "main") {
        if settings {
            if let Ok(mut url) = main.url() {
                url.set_fragment(Some("settings"));
                let _ = main.navigate(url);
            }
        }
        let _ = main.unminimize();
        let _ = main.show();
        let _ = main.set_focus();
    } else if let Some(startup) = app.get_webview_window("startup") {
        let _ = startup.show();
        let _ = startup.set_focus();
    }
}

fn endpoint_for(window: &WebviewWindow, main_only: bool) -> Result<ServiceEndpoint, String> {
    let app = window.app_handle();
    let runtime = app.state::<Runtime>();
    let inner = runtime
        .inner
        .lock()
        .map_err(|_| "Desktop state unavailable")?;
    let expected_main = format!("main-{}", inner.generation);
    let expected_quick = format!("quick-{}", inner.generation);
    if window.label() != expected_main && (main_only || window.label() != expected_quick) {
        return Err("This window is not authorized".into());
    }
    let endpoint = inner.endpoint.clone().ok_or("Service is not ready")?;
    let url = window.url().map_err(|_| "Window origin unavailable")?;
    if !endpoint.matches_origin(url.scheme(), url.host_str(), url.port_or_known_default())
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("This origin is not authorized".into());
    }
    Ok(endpoint)
}

#[tauri::command]
fn startup_state(window: WebviewWindow, app: tauri::AppHandle) -> Result<Value, String> {
    if window.label() != "startup" {
        return Err("This window is not authorized".into());
    }
    let runtime = app.state::<Runtime>();
    let inner = runtime
        .inner
        .lock()
        .map_err(|_| "Desktop state unavailable")?;
    // Only static error codes and safe lifecycle fields, never raw stdout/stderr.
    let summary = inner
        .child
        .as_ref()
        .map(|child| child.diagnostics())
        .unwrap_or_else(|| format!("seekr {}\nservice not attached", env!("CARGO_PKG_VERSION")));
    let diagnostics = format!(
        "{summary}\nplatform: {} {}\nstartup: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        inner.error.as_deref().unwrap_or("starting")
    );
    Ok(json!({"error": inner.error, "diagnostics": diagnostics}))
}

#[tauri::command]
fn get_service_session(window: WebviewWindow) -> Result<Value, String> {
    Ok(endpoint_for(&window, false)?.session())
}

#[tauri::command]
fn desktop_ready(window: WebviewWindow, app: tauri::AppHandle) -> Result<(), String> {
    endpoint_for(&window, false)?;
    let ready = {
        let runtime = app.state::<Runtime>();
        let mut inner = runtime
            .inner
            .lock()
            .map_err(|_| "Desktop state unavailable")?;
        if window.label().starts_with("main-") {
            inner.main_ready = true;
        } else {
            inner.quick_ready = true;
        }
        inner.main_ready && inner.quick_ready
    };
    if ready {
        if let Some(startup) = app.get_webview_window("startup") {
            let _ = startup.hide();
        }
    }
    Ok(())
}

#[tauri::command]
fn get_desktop_settings(window: WebviewWindow, app: tauri::AppHandle) -> Result<Value, String> {
    endpoint_for(&window, true)?;
    let runtime = app.state::<Runtime>();
    let inner = runtime
        .inner
        .lock()
        .map_err(|_| "Desktop state unavailable")?;
    Ok(
        json!({"settings": inner.settings, "shortcut_error": inner.shortcut_error,
              "version": env!("CARGO_PKG_VERSION"),
              "available_update": inner.pending_update.as_ref().map(|update| &update.version)}),
    )
}

fn register_shortcut(app: &tauri::AppHandle, accelerator: &str) -> Result<(), String> {
    let shortcut: Shortcut = accelerator
        .parse()
        .map_err(|_| "Invalid keyboard shortcut")?;
    app.global_shortcut()
        .on_shortcut(shortcut, |app, _, event| {
            if event.state() == ShortcutState::Pressed {
                if let Some(quick) = window(app, "quick") {
                    let _ = quick.show();
                    let _ = quick.set_focus();
                }
            }
        })
        .map_err(|_| "Shortcut is already used by another app".into())
}

#[tauri::command]
fn set_desktop_settings(
    window: WebviewWindow,
    app: tauri::AppHandle,
    mut settings: DesktopSettings,
) -> Result<(), String> {
    endpoint_for(&window, true)?;
    let runtime = app.state::<Runtime>();
    let mut inner = runtime
        .inner
        .lock()
        .map_err(|_| "Desktop state unavailable")?;
    let old = inner.settings.clone();
    settings.last_update_check = old.last_update_check;
    settings.update_prompted |= old.update_prompted;
    let directory = inner
        .settings_dir
        .clone()
        .ok_or("Settings directory unavailable")?;
    let changed = old.shortcut != settings.shortcut;
    // Register the replacement before removing the old binding.
    if changed {
        register_shortcut(&app, &settings.shortcut)?;
    }
    let auto = app.autolaunch();
    let autostart_result = if settings.start_at_login == old.start_at_login {
        Ok(())
    } else if settings.start_at_login {
        auto.enable()
    } else {
        auto.disable()
    };
    if autostart_result.is_err() || settings::save(&directory, &settings).is_err() {
        if changed {
            if let Ok(shortcut) = settings.shortcut.parse::<Shortcut>() {
                let _ = app.global_shortcut().unregister(shortcut);
            }
        }
        if settings.start_at_login != old.start_at_login {
            if old.start_at_login {
                let _ = auto.enable();
            } else {
                let _ = auto.disable();
            }
        }
        return Err("Could not save desktop settings; previous settings retained".into());
    }
    if changed {
        if let Ok(shortcut) = old.shortcut.parse::<Shortcut>() {
            let _ = app.global_shortcut().unregister(shortcut);
        }
    }
    inner.settings = settings;
    if changed {
        inner.shortcut_error = false;
    }
    Ok(())
}

#[tauri::command]
fn pick_folder(window: WebviewWindow, app: tauri::AppHandle) -> Result<Option<String>, String> {
    endpoint_for(&window, true)?;
    Ok(app
        .dialog()
        .file()
        .blocking_pick_folder()
        .and_then(|path| path.into_path().ok())
        .map(|path| path.to_string_lossy().into_owned()))
}

#[tauri::command]
fn hide_quick(window: WebviewWindow) -> Result<(), String> {
    endpoint_for(&window, false)?;
    if !window.label().starts_with("quick-") {
        return Err("Only quick search can hide itself".into());
    }
    window
        .hide()
        .map_err(|_| "Could not hide quick search".into())
}

#[tauri::command]
fn show_in_main(window: WebviewWindow, app: tauri::AppHandle, chunk_id: u64) -> Result<(), String> {
    let endpoint = endpoint_for(&window, false)?;
    if !window.label().starts_with("quick-") || chunk_id == 0 || chunk_id > 9_007_199_254_740_991 {
        return Err("Invalid quick-search selection".into());
    }
    let main = crate::window(&app, "main").ok_or("Main window is unavailable")?;
    let url = format!("{}/#preview={chunk_id}", endpoint.origin())
        .parse()
        .map_err(|_| "Invalid preview URL")?;
    main.navigate(url).map_err(|_| "Could not show passage")?;
    show_main(&app, false);
    let _ = window.hide();
    Ok(())
}

#[tauri::command]
async fn check_updates_now(
    window: WebviewWindow,
    app: tauri::AppHandle,
) -> Result<Option<String>, String> {
    endpoint_for(&window, true)?;
    check_update(&app).await
}

async fn check_update(app: &tauri::AppHandle) -> Result<Option<String>, String> {
    use tauri_plugin_updater::UpdaterExt;
    {
        let runtime = app.state::<Runtime>();
        let inner = runtime
            .inner
            .lock()
            .map_err(|_| "Desktop state unavailable")?;
        if !inner.settings.update_check {
            return Err("Enable update checks first".into());
        }
    }
    // A real public key is an owner gate; never ship a fake key or disable signatures.
    let key = option_env!("SEEKR_UPDATER_PUBLIC_KEY")
        .filter(|key| !key.is_empty())
        .ok_or("Signed updates are not configured in this development build")?;
    let before_exit = app.clone();
    let updater = app
        .updater_builder()
        .pubkey(key)
        .endpoints(vec![
            "https://github.com/Swarsin/seekr/releases/latest/download/latest.json"
                .parse()
                .map_err(|_| "Invalid update endpoint")?,
        ])
        .map_err(|_| "Invalid update configuration")?
        .timeout(Duration::from_secs(15))
        .on_before_exit(move || shutdown(&before_exit))
        .build()
        .map_err(|_| "Could not prepare update check")?;
    let update = updater
        .check()
        .await
        .map_err(|_| "Could not check for signed updates")?;
    let runtime = app.state::<Runtime>();
    let mut inner = runtime
        .inner
        .lock()
        .map_err(|_| "Desktop state unavailable")?;
    inner.settings.last_update_check = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_secs());
    if let Some(directory) = &inner.settings_dir {
        settings::save(directory, &inner.settings)
            .map_err(|_| "Could not save update-check time")?;
    }
    let version = update.as_ref().map(|update| update.version.clone());
    inner.pending_update = update;
    Ok(version)
}

#[tauri::command]
async fn install_update(window: WebviewWindow, app: tauri::AppHandle) -> Result<(), String> {
    use tauri_plugin_dialog::MessageDialogButtons;
    endpoint_for(&window, true)?;
    let update = {
        let runtime = app.state::<Runtime>();
        let mut inner = runtime
            .inner
            .lock()
            .map_err(|_| "Desktop state unavailable")?;
        if !inner.settings.update_check {
            return Err("Enable update checks first".into());
        }
        inner
            .pending_update
            .take()
            .ok_or("Check for a signed update first")?
    };
    if !app
        .dialog()
        .message(format!("Install seekr {} and restart?", update.version))
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Install and restart".into(),
            "Later".into(),
        ))
        .blocking_show()
    {
        app.state::<Runtime>()
            .inner
            .lock()
            .map_err(|_| "Desktop state unavailable")?
            .pending_update = Some(update);
        return Ok(());
    }
    // A setting changed while the confirmation was open must still win.
    if !app
        .state::<Runtime>()
        .inner
        .lock()
        .map_err(|_| "Desktop state unavailable")?
        .settings
        .update_check
    {
        return Err("Update checks have been disabled".into());
    }
    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|_| "The signed update could not be installed. Reopen seekr if needed.")?;
    shutdown(&app);
    app.restart()
}

fn fail(app: &tauri::AppHandle, error: &str) {
    let runtime = app.state::<Runtime>();
    {
        let mut inner = runtime.inner.lock().unwrap();
        inner.endpoint = None;
        inner.error = Some(error.into());
    }
    if let Some(startup) = app.get_webview_window("startup") {
        let _ = startup.show();
        let _ = startup.set_focus();
    }
}

fn create_windows(
    app: &tauri::AppHandle,
    endpoint: &ServiceEndpoint,
    generation: u64,
) -> Result<(), String> {
    for kind in ["main", "quick"] {
        let label = format!("{kind}-{generation}");
        // Capabilities cannot be revoked in the current API. On restart we destroy
        // both old webviews and use never-reused labels, plus current-origin
        // checks inside every custom command. Old grants authorize no live window.
        let capability = json!({
            "identifier": format!("{label}-service"),
            "local": false,
            "windows": [label],
            "remote": {"urls": [format!("{}/*", endpoint.origin())]},
            "permissions": ["allow-service-session", if kind == "main" {
                "allow-main-controls"
            } else { "allow-quick-controls" }]
        })
        .to_string();
        app.add_capability(capability.as_str())
            .map_err(|_| "Could not scope desktop permissions")?;
        let path = if kind == "quick" { "/quick" } else { "/" };
        let url = format!("{}{path}", endpoint.origin())
            .parse()
            .map_err(|_| "Invalid service URL")?;
        let allowed = endpoint.clone();
        let quick = kind == "quick";
        let built = WebviewWindowBuilder::new(app, label.as_str(), WebviewUrl::External(url))
            .title("seekr")
            .inner_size(
                if quick { 640.0 } else { 1100.0 },
                if quick { 420.0 } else { 760.0 },
            )
            .visible(!quick)
            .decorations(!quick)
            .always_on_top(quick)
            .skip_taskbar(quick)
            .center()
            .on_navigation(move |url| {
                allowed.matches_origin(url.scheme(), url.host_str(), url.port_or_known_default())
                    && url.username().is_empty()
                    && url.password().is_none()
            })
            .build()
            .map_err(|_| "Could not create the search window")?;
        let cloned = built.clone();
        let handle = app.clone();
        built.on_window_event(move |event| match event {
            tauri::WindowEvent::CloseRequested { api, .. } => {
                if !handle.state::<Runtime>().exiting.load(Ordering::Acquire) {
                    api.prevent_close();
                    let _ = cloned.hide();
                }
            }
            tauri::WindowEvent::Focused(false) if quick => {
                let _ = cloned.hide();
            }
            _ => {}
        });
    }
    Ok(())
}

fn close_search_windows(app: &tauri::AppHandle) {
    for (label, window) in app.webview_windows() {
        if label.starts_with("main-") || label.starts_with("quick-") {
            let _ = window.destroy();
        }
    }
}

fn supervise(app: tauri::AppHandle, resources: PathBuf) {
    let mut policy = RestartPolicy::default();
    loop {
        if app.state::<Runtime>().exiting.load(Ordering::Acquire) {
            return;
        }
        let started = Sidecar::spawn(&resources, env!("CARGO_PKG_VERSION"));
        if app.state::<Runtime>().exiting.load(Ordering::Acquire) {
            drop(started); // closes the pipe of any child started during Quit
            return;
        }
        match started {
            Ok(child) => {
                let endpoint = ServiceEndpoint::from_handshake(&child.handshake);
                let attached = !child.is_owned();
                if let Err(error) = endpoint.verify_identity() {
                    fail(&app, error);
                    return; // drops only our owned child/probe
                }
                let config = endpoint
                    .status()
                    .ok()
                    .and_then(|status| status["config"]["path"].as_str().map(PathBuf::from))
                    .and_then(|path| path.parent().map(|parent| parent.to_path_buf()));
                let generation;
                {
                    let runtime = app.state::<Runtime>();
                    let mut inner = runtime.inner.lock().unwrap();
                    inner.generation += 1;
                    generation = inner.generation;
                    inner.endpoint = Some(endpoint.clone());
                    inner.child = Some(child);
                    inner.error = None;
                    inner.main_ready = false;
                    inner.quick_ready = false;
                    if inner.settings_dir.is_none() {
                        inner.settings_dir = config;
                        if let Some(directory) = &inner.settings_dir {
                            inner.settings = settings::load(directory);
                        }
                        inner.shortcut_error =
                            register_shortcut(&app, &inner.settings.shortcut).is_err();
                    }
                }
                if app.state::<Runtime>().exiting.load(Ordering::Acquire) {
                    let child = app.state::<Runtime>().inner.lock().unwrap().child.take();
                    drop(child); // never shuts down a CLI-owned service
                    return;
                }
                if let Err(error) = create_windows(&app, &endpoint, generation) {
                    close_search_windows(&app);
                    fail(&app, &error);
                    return;
                }
                let mut liveness_failures = 0_u8;
                let mut next_liveness = Instant::now() + Duration::from_secs(5);
                let page_deadline = Instant::now() + Duration::from_secs(15);
                loop {
                    thread::sleep(Duration::from_millis(250));
                    let runtime = app.state::<Runtime>();
                    if runtime.exiting.load(Ordering::Acquire) {
                        return;
                    }
                    let (exited, page_ready) = {
                        let mut inner = runtime.inner.lock().unwrap();
                        (
                            inner.child.as_mut().is_some_and(|child| child.has_exited()),
                            inner.main_ready && inner.quick_ready,
                        )
                    };
                    if exited {
                        break;
                    }
                    if attached && Instant::now() >= next_liveness {
                        let healthy = endpoint
                            .status()
                            .ok()
                            .is_some_and(|status| endpoint.is_current_status(&status));
                        if healthy {
                            liveness_failures = 0;
                        } else {
                            liveness_failures += 1;
                        }
                        next_liveness = Instant::now() + Duration::from_secs(5);
                        if liveness_failures >= 3 {
                            break;
                        }
                    }
                    if !page_ready && Instant::now() > page_deadline {
                        close_search_windows(&app);
                        fail(
                            &app,
                            "The search UI could not connect. Copy diagnostics and reopen seekr.",
                        );
                        let child = runtime.inner.lock().unwrap().child.take();
                        drop(child); // never shuts down a CLI-owned service
                        return;
                    }
                }
                close_search_windows(&app);
                let runtime = app.state::<Runtime>();
                let mut inner = runtime.inner.lock().unwrap();
                inner.endpoint = None;
                inner.child.take(); // EOF/kill only an owned process
            }
            Err(error) => {
                fail(&app, error);
            }
        }
        if !policy.should_restart(Instant::now()) {
            fail(
                &app,
                "The local service stopped repeatedly. Reopen seekr to try again.",
            );
            return;
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn shutdown(app: &tauri::AppHandle) {
    let runtime = app.state::<Runtime>();
    runtime.exiting.store(true, Ordering::Release);
    let child = runtime.inner.lock().unwrap().child.take();
    if let Some(mut child) = child {
        child.shutdown();
    }
}

fn tray(app: &tauri::AppHandle) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
    use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
    let status = MenuItem::with_id(app, "status", "Starting seekr…", false, None::<&str>)?;
    let open = MenuItem::with_id(app, "open", "Open seekr", true, None::<&str>)?;
    let pause = MenuItem::with_id(app, "pause", "Pause indexing", true, None::<&str>)?;
    let settings = MenuItem::with_id(app, "settings", "Settings", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit seekr", true, None::<&str>)?;
    let separator = PredefinedMenuItem::separator(app)?;
    let menu = Menu::with_items(app, &[&status, &open, &pause, &settings, &separator, &quit])?;
    // A monochrome magnifier is template-compatible on macOS.
    let mut pixels = vec![0_u8; 32 * 32 * 4];
    for y in 0..32_i32 {
        for x in 0..32_i32 {
            let d = (x - 13).pow(2) + (y - 13).pow(2);
            if (64..=121).contains(&d) || (x > 19 && y > 19 && (x - y).abs() < 3) {
                let index = ((y * 32 + x) * 4) as usize;
                if !cfg!(target_os = "macos") {
                    pixels[index..index + 3].copy_from_slice(&[80, 140, 230]);
                }
                pixels[index + 3] = 255;
            }
        }
    }
    let icon = tauri::image::Image::new_owned(pixels, 32, 32);
    let builder = TrayIconBuilder::with_id("seekr").menu(&menu);
    #[cfg(target_os = "macos")]
    let builder = builder.icon_templated(icon);
    #[cfg(not(target_os = "macos"))]
    let builder = builder.icon(icon);
    builder
        .show_menu_on_left_click(cfg!(target_os = "macos"))
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => show_main(app, false),
            "settings" => show_main(app, true),
            "quit" => {
                shutdown(app);
                app.exit(0);
            }
            "pause" => {
                let app = app.clone();
                thread::spawn(move || {
                    let endpoint = app
                        .state::<Runtime>()
                        .inner
                        .lock()
                        .unwrap()
                        .endpoint
                        .clone();
                    if let Some(endpoint) = endpoint {
                        let result = endpoint.status().and_then(|status| {
                            endpoint.set_watch_paused(status["activity"]["watch_paused"] != true)
                        });
                        if result.is_err() {
                            show_main(&app, false);
                        }
                    }
                });
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if matches!(
                event,
                TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                }
            ) {
                show_main(tray.app_handle(), false);
            }
        })
        .build(app)?;
    let app = app.clone();
    thread::spawn(move || loop {
        if app.state::<Runtime>().exiting.load(Ordering::Acquire) {
            break;
        }
        let (endpoint, conflict) = {
            let runtime = app.state::<Runtime>();
            let inner = runtime.inner.lock().unwrap();
            (inner.endpoint.clone(), inner.shortcut_error)
        };
        let snapshot = endpoint.and_then(|endpoint| endpoint.status().ok());
        let text = snapshot
            .as_ref()
            .map(tray_status)
            .unwrap_or("Error — open seekr");
        let _ = status.set_text(text);
        let paused = snapshot
            .as_ref()
            .is_some_and(|status| status["activity"]["watch_paused"] == true);
        let _ = pause.set_text(if paused {
            "Resume indexing"
        } else {
            "Pause indexing"
        });
        if let Some(tray) = app.tray_by_id("seekr") {
            let _ = tray.set_tooltip(Some(if conflict {
                "seekr — shortcut unavailable, change it in Settings"
            } else {
                text
            }));
        }
        if option_env!("SEEKR_UPDATER_PUBLIC_KEY").is_some_and(|key| !key.is_empty()) {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_secs())
                .unwrap_or(0);
            let eligible = {
                let runtime = app.state::<Runtime>();
                let mut inner = runtime.inner.lock().unwrap();
                if settings::should_check(&inner.settings, now) {
                    // Reserve an attempt before any network call, including
                    // failures, so an offline machine does not retry every 5s.
                    inner.settings.last_update_check = Some(now);
                    inner
                        .settings_dir
                        .as_ref()
                        .is_some_and(|directory| settings::save(directory, &inner.settings).is_ok())
                } else {
                    false
                }
            };
            if eligible {
                let handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    if let Ok(Some(version)) = check_update(&handle).await {
                        handle.dialog().message(format!(
                            "seekr {version} is available. Open Settings to install the signed update."
                        )).show(|_| {});
                    }
                });
            }
        }
        thread::sleep(Duration::from_secs(5));
    });
    Ok(())
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            show_main(app, false)
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_autostart::Builder::new().build())
        .manage(Runtime {
            inner: Mutex::new(Inner::default()),
            exiting: AtomicBool::new(false),
        })
        .invoke_handler(tauri::generate_handler![
            startup_state,
            get_service_session,
            desktop_ready,
            get_desktop_settings,
            set_desktop_settings,
            pick_folder,
            show_in_main,
            hide_quick,
            check_updates_now,
            install_update,
        ])
        .setup(|app| {
            if let Some(startup) = app.get_webview_window("startup") {
                let handle = app.handle().clone();
                startup.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        shutdown(&handle);
                        handle.exit(0);
                    }
                });
            }
            if tray(app.handle()).is_err() {
                fail(
                    app.handle(),
                    "Could not initialize the tray. Reopen seekr to try again.",
                );
                return Ok(());
            }
            if let Some(key) = option_env!("SEEKR_UPDATER_PUBLIC_KEY").filter(|key| !key.is_empty())
            {
                if app
                    .handle()
                    .plugin(tauri_plugin_updater::Builder::new().pubkey(key).build())
                    .is_err()
                {
                    fail(app.handle(), "Signed update configuration is invalid.");
                    return Ok(());
                }
            }
            let resources = match app.path().resource_dir() {
                Ok(resources) => resources,
                Err(_) => {
                    fail(app.handle(), "Bundled resources are unavailable.");
                    return Ok(());
                }
            };
            let handle = app.handle().clone();
            thread::spawn(move || supervise(handle, resources));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("seekr could not initialize its desktop runtime");
    app.run(|handle, event| {
        if matches!(event, tauri::RunEvent::Exit) {
            shutdown(handle);
        }
    });
}
