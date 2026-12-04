#![deny(clippy::unwrap_used)]
// By default, Windows creates an additional console window for our program.
//
//
// This is silently ignored on non-windows systems.
// See https://docs.microsoft.com/en-us/cpp/build/reference/subsystem?view=msvc-160 for details.
#![windows_subsystem = "windows"]

mod app;
mod backends;
mod cli;
mod custom_event;
mod dbus;
mod gui;
mod log;
mod player;
mod preferences;
#[cfg(feature = "stats")]
mod stats;
#[cfg(feature = "tracy")]
mod tracy;
mod util;
#[cfg(windows)]
mod windows;

use crate::preferences::GlobalPreferences;
use anyhow::{Context, Error};
use app::App;
use chrono::Utc;
#[cfg(feature = "shell-completions")]
use clap::CommandFactory;
use clap::Parser;
use cli::Opt;
use rfd::MessageDialogResult;
use ruffle_core::StaticCallstack;
use ruffle_core::backend::navigator::SocketMode;
use std::cell::RefCell;
use std::env;
use std::fs::File;
use std::panic::PanicHookInfo;
use std::path::PathBuf;
use std::sync::OnceLock;
use tracing_appender::non_blocking::NonBlockingBuilder;
use tracing_subscriber::fmt::Layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use url::Url;

static CRASH_DIRECTORY: OnceLock<PathBuf> = OnceLock::new();

thread_local! {
    static CALLSTACK: RefCell<Option<StaticCallstack>> = RefCell::default();
    static RENDER_INFO: RefCell<Option<String>> = RefCell::default();
    static SWF_INFO: RefCell<Option<String>> = RefCell::default();
}

#[cfg(feature = "tracy")]
#[global_allocator]
static GLOBAL: tracing_tracy::client::ProfiledAllocator<std::alloc::System> =
    tracing_tracy::client::ProfiledAllocator::new(std::alloc::System, 0);

const AQW_LOADER_URL: &str = "https://game.aq.com/game/gamefiles/Loader4.swf?ver=a";

// Each writer allocates and initializes every slot up front.
const BUFFERED_LOG_LINES: usize = 8192;

static RUFFLE_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    "-",
    env!("CFG_RELEASE_CHANNEL"),
    " (",
    env!("VERGEN_GIT_SHA"),
    " ",
    env!("VERGEN_GIT_COMMIT_DATE"),
    ")"
);

fn truncate_to_line_boundary(text: String, max_len: usize) -> String {
    if text.len() <= max_len {
        return text;
    }
    let mut truncated = String::with_capacity(max_len + 10);
    for line in text.lines() {
        if truncated.len() + line.len() > max_len {
            break;
        }
        truncated.push_str(line);
        truncated.push('\n');
    }
    format!("{truncated}[...]")
}

fn panic_hook(info: &PanicHookInfo) {
    let mut callstack = None;
    CALLSTACK.with(|c| {
        if let Some(c) = &*c.borrow() {
            c.avm2(|c| callstack = Some(c.to_string()));
        }
    });
    if let Some(callstack) = &callstack {
        println!("AVM2 stack trace: {callstack}");
    }
    let swf_name = SWF_INFO.with(|i| i.take());
    let render_info = RENDER_INFO.with(|i| i.take());

    let backtrace = std::backtrace::Backtrace::force_capture();
    let panic_text = format!("```\n{info}\n\nStack trace:\n{backtrace}\n```");
    let mut extra_info = vec![];
    if let Some(swf_name) = &swf_name {
        extra_info.push(format!("Filename: {swf_name}\n"));
    }
    if let Some(callstack) = &callstack {
        extra_info.push(format!("### AVM2 Callstack\n```{callstack}\n```\n"));
    }
    if let Some(render_info) = &render_info {
        extra_info.push(format!("### Render Info\n{render_info}\n"));
    }
    let extra_info = extra_info.join("\n");

    let crash_file = CRASH_DIRECTORY.get().and_then(|directory| {
        let path = directory.join(Utc::now().format("crash_%F_%H-%M-%S.md").to_string());
        let report = format!(
            "Ruffle {RUFFLE_VERSION} on {}\n\n{panic_text}\n\n{extra_info}",
            os_info::get()
        );
        std::fs::write(&path, report).ok().map(|()| path)
    });
    let saved = crash_file
        .map(|path| format!("A crash report was saved to {}.\n\n", path.display()))
        .unwrap_or_default();

    let message = info.payload_as_str().unwrap_or("panic occurred");

    if rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("Ruffle")
        .set_description(format!(
            "Ruffle has encountered a fatal error, this is a bug.\n\n\
            {message}\n\n\
            {saved}\
            Please report this to us so that we can fix it. Thank you!\n\
            Pressing Yes will open a browser window."
        ))
        .set_buttons(rfd::MessageButtons::YesNo)
        .show()
        == MessageDialogResult::Yes
    {
        // The URL cannot be too long.
        let panic_text = truncate_to_line_boundary(panic_text, 2048);

        let mut params = vec![
            ("panic_text", panic_text),
            ("platform", "Desktop app".to_string()),
            ("operating_system", os_info::get().to_string()),
            ("ruffle_version", RUFFLE_VERSION.to_string()),
        ];
        if let Some(swf_name) = swf_name {
            params.push(("title", format!("Crash on {swf_name}")));
        }
        if !extra_info.is_empty() {
            params.push(("extra_info", extra_info));
        }
        if let Ok(url) = Url::parse_with_params(
            "https://github.com/ruffle-rs/ruffle/issues/new?assignees=&labels=bug&template=crash_report.yml",
            &params,
        ) {
            let _ = webbrowser::open(url.as_str());
        }
    }
}

fn main() -> Result<(), Error> {
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        prev_hook(info);
        panic_hook(info);
    }));

    #[cfg(windows)]
    let _console = windows::Console::attach();

    let mut opt = Opt::parse();
    if opt.movie_url.is_none() {
        opt.movie_url = Some(Url::parse(AQW_LOADER_URL)?);
        opt.no_gui = true;
        opt.tcp_connections.get_or_insert(SocketMode::Allow);
    }

    #[cfg(feature = "shell-completions")]
    if let Some(shell) = opt.completions {
        let mut cmd = Opt::command();
        clap_complete::generate(shell, &mut cmd, "ruffle", &mut std::io::stdout());
        return Ok(());
    }

    let preferences = GlobalPreferences::load(opt)?;

    let logs_path = &preferences.cli.cache_directory.join("log");
    let log_path = preferences.log_filename_pattern().create_path(logs_path);
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let _ = CRASH_DIRECTORY.set(logs_path.clone());
    if let Err(err) = migrate_logs(&preferences, logs_path) {
        tracing::warn!("Failed to migrate logs: {}", err);
    }

    // [NA] `_guard` cannot be `_` or it'll immediately drop
    // https://docs.rs/tracing-appender/latest/tracing_appender/non_blocking/index.html
    let log_writer = || NonBlockingBuilder::default().buffered_lines_limit(BUFFERED_LOG_LINES);
    let (non_blocking_file, _file_guard) = log_writer().finish(File::create(log_path)?);
    let (non_blocking_stdout, _stdout_guard) = log_writer().finish(std::io::stdout());

    let env_filter = tracing_subscriber::EnvFilter::builder()
        .parse_lossy(env::var("RUST_LOG").as_deref().unwrap_or("error"));

    let subscriber = tracing_subscriber::registry()
        .with(env_filter)
        .with(Layer::new().with_writer(non_blocking_stdout))
        .with(Layer::new().with_writer(non_blocking_file).with_ansi(false));

    #[cfg(feature = "tracy")]
    let subscriber = {
        let tracy_subscriber = tracing_tracy::TracyLayer::new(tracy::RuffleTracyConfig::default());
        subscriber.with(tracy_subscriber)
    };

    subscriber.init();

    let result = App::new(preferences).and_then(|(mut app, event_loop)| {
        event_loop.run_app(&mut app).context("Event loop failure")
    });

    #[cfg(windows)]
    if let Err(error) = &result {
        eprintln!("{:?}", error)
    }

    result
}

/// Move logs from config directory into proper log directory.
///
/// This exists because in older versions Ruffle created log files in the config directory.
///
/// TODO Remove this after some time.
fn migrate_logs(
    preferences: &GlobalPreferences,
    log_path: &std::path::Path,
) -> std::io::Result<()> {
    tracing::debug!("Migrating logs from config directory to log directory");
    let config_path = &preferences.cli.config;
    let paths = std::fs::read_dir(config_path)?;

    for dir in paths.flatten() {
        if dir.file_name().as_encoded_bytes().ends_with(b".log") {
            let src = dir.path();
            let dest = log_path.join(dir.file_name());
            tracing::info!(
                "Moving log file {} -> {}",
                src.to_string_lossy(),
                dest.to_string_lossy()
            );
            if let Err(err) = std::fs::rename(&src, &dest) {
                tracing::warn!(
                    "Failed to move log file {} -> {}: {err}",
                    src.to_string_lossy(),
                    dest.to_string_lossy()
                )
            }
        }
    }

    Ok(())
}
