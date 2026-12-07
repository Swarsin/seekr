fn main() {
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&[
            "startup_state",
            "get_service_session",
            "desktop_ready",
            "get_desktop_settings",
            "set_desktop_settings",
            "pick_folder",
            "show_in_main",
            "hide_quick",
            "check_updates_now",
            "install_update",
        ]),
    ))
    .expect("could not build seekr desktop resources");
}
