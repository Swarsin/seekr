use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct DesktopSettings {
    pub update_check: bool,
    pub update_prompted: bool,
    pub shortcut: String,
    pub start_at_login: bool,
    pub last_update_check: Option<u64>,
}

pub fn default_shortcut(os: &str) -> &'static str {
    if os == "macos" {
        "Alt+Space"
    } else {
        "Ctrl+Shift+Space"
    }
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            update_check: false,
            update_prompted: false,
            shortcut: default_shortcut(std::env::consts::OS).into(),
            start_at_login: false,
            last_update_check: None,
        }
    }
}

pub fn load(dir: &Path) -> DesktopSettings {
    fs::read(dir.join("desktop.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

pub fn save(dir: &Path, settings: &DesktopSettings) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let temporary = dir.join(format!(".desktop-{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(settings)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary)?;
    let result = (|| {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, dir.join("desktop.json"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

/// No network implementation is invoked by this pure eligibility check.
pub fn should_check(settings: &DesktopSettings, now: u64) -> bool {
    settings.update_check
        && settings
            .last_update_check
            .is_none_or(|last| now.saturating_sub(last) >= 86_400)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_private_and_platform_specific() {
        let settings = DesktopSettings::default();
        assert!(!settings.update_check);
        assert!(!settings.start_at_login);
        assert!(!should_check(&settings, u64::MAX));
        assert_eq!(default_shortcut("macos"), "Alt+Space");
        assert_eq!(default_shortcut("windows"), "Ctrl+Shift+Space");
    }

    #[test]
    fn checks_only_when_opted_in_and_stale() {
        let mut settings = DesktopSettings {
            update_check: true,
            ..DesktopSettings::default()
        };
        assert!(should_check(&settings, 1));
        settings.last_update_check = Some(100);
        assert!(!should_check(&settings, 99));
        assert!(!should_check(&settings, 86_499));
        assert!(should_check(&settings, 86_500));
        settings.update_check = false;
        assert!(!should_check(&settings, u64::MAX));
    }

    #[test]
    fn round_trip_corruption_and_atomic_replace() {
        let dir = std::env::temp_dir().join(format!("seekr-settings-{}", std::process::id()));
        assert!(!dir.exists(), "test directory already exists");
        assert_eq!(load(&dir), DesktopSettings::default());
        let first = DesktopSettings::default();
        save(&dir, &first).unwrap();
        assert_eq!(load(&dir), first);
        let second = DesktopSettings {
            shortcut: "Ctrl+Shift+K".into(),
            ..first
        };
        save(&dir, &second).unwrap();
        assert_eq!(load(&dir), second);
        fs::write(dir.join("desktop.json"), b"corrupt").unwrap();
        assert_eq!(load(&dir), DesktopSettings::default());
        fs::remove_file(dir.join("desktop.json")).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
