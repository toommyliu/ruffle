use crate::{CALLSTACK, RENDER_INFO, REPOSITORY, RUFFLE_VERSION, SWF_INFO};
use chrono::Utc;
use rfd::MessageDialogResult;
use std::backtrace::Backtrace;
use std::fmt::Write;
use std::panic::PanicHookInfo;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;
use url::Url;

pub static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
static STARTED: OnceLock<Instant> = OnceLock::new();

// The URL cannot be too long.
const ISSUE_BODY_LIMIT: usize = 4096;

const PANIC_FRAMES: [&str; 3] = ["std::panicking::", "core::panicking::", "rust_begin_unwind"];

pub fn install() {
    STARTED.get_or_init(Instant::now);
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        prev_hook(info);
        on_panic(info);
    }));
}

fn on_panic(info: &PanicHookInfo) {
    let mut callstack = None;
    CALLSTACK.with(|c| {
        if let Some(c) = &*c.borrow() {
            c.avm2(|c| callstack = Some(c.to_string()));
        }
    });
    if let Some(callstack) = &callstack {
        println!("AVM2 stack trace: {callstack}");
    }

    let message = info.payload_as_str().unwrap_or("panic occurred");
    let report = redact(&describe(info, message, callstack.as_deref()));
    let file = DIRECTORY.get().and_then(|directory| {
        let path = directory.join(Utc::now().format("crash_%F_%H-%M-%S.md").to_string());
        std::fs::write(&path, &report).ok().map(|()| path)
    });
    let saved = file
        .as_ref()
        .map(|path| format!("A crash report was saved to {}.\n\n", path.display()))
        .unwrap_or_default();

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
        let mut body = report;
        if body.len() > ISSUE_BODY_LIMIT {
            body = truncate_to_line_boundary(body, ISSUE_BODY_LIMIT - 200);
            if let Some(name) = file.as_ref().and_then(|path| path.file_name()) {
                let _ = write!(
                    body,
                    "\n\nThe full report is {} in Ruffle's log folder. Please attach it.",
                    name.display()
                );
            }
        }
        let title = format!("Crash: {}", message.lines().next().unwrap_or_default());
        let title: String = redact(&title).chars().take(120).collect();
        if let Ok(url) = Url::parse_with_params(
            &format!("{REPOSITORY}/issues/new"),
            [("title", title), ("body", body)],
        ) {
            let _ = webbrowser::open(url.as_str());
        }
    }
}

fn describe(info: &PanicHookInfo, message: &str, callstack: Option<&str>) -> String {
    let mut report = String::new();
    let location = info.location().map(ToString::to_string).unwrap_or_default();
    let thread = std::thread::current();
    let thread = thread.name().unwrap_or("unnamed");
    let _ = writeln!(
        report,
        "## Crash\n\n```\n{message}\n```\n\nAt `{location}` on thread `{thread}`.\n"
    );

    let _ = writeln!(report, "## Environment\n");
    let _ = writeln!(report, "- Ruffle: {RUFFLE_VERSION}");
    let _ = writeln!(report, "- OS: {}", os_info::get());
    if let Some(gpu) = RENDER_INFO.with(|i| i.take()) {
        let _ = writeln!(report, "- GPU: {gpu}");
    }
    if let Some(ram) = installed_memory() {
        let _ = writeln!(report, "- RAM: {} GB", ram >> 30);
    }
    if let Some((footprint, peak)) = footprint() {
        let _ = writeln!(
            report,
            "- Footprint: {} MB, peak {} MB",
            footprint >> 20,
            peak >> 20
        );
    }
    if let Some(started) = STARTED.get() {
        let seconds = started.elapsed().as_secs();
        let _ = writeln!(report, "- Uptime: {}m {}s", seconds / 60, seconds % 60);
    }
    if let Some(movie) = SWF_INFO.with(|i| i.take()) {
        let _ = writeln!(report, "- Movie: {movie}");
    }

    if let Some(callstack) = callstack {
        let _ = writeln!(report, "\n## AVM2 call stack\n\n```{callstack}\n```");
    }
    let _ = writeln!(report, "\n## Backtrace\n\n```\n{}\n```", backtrace());
    report
}

fn backtrace() -> String {
    let backtrace = Backtrace::force_capture().to_string();
    let lines: Vec<&str> = backtrace.lines().collect();
    let start = lines
        .iter()
        .rposition(|line| PANIC_FRAMES.iter().any(|frame| line.contains(frame)))
        .map_or(0, |i| i + 1);
    lines[start..]
        .iter()
        .skip_while(|line| line.trim_start().starts_with("at "))
        .copied()
        .collect::<Vec<_>>()
        .join("\n")
}

fn redact(text: &str) -> String {
    match dirs::home_dir() {
        Some(home) if home.as_os_str().len() > 1 => text.replace(&*home.to_string_lossy(), "~"),
        _ => text.to_string(),
    }
}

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

#[cfg(target_os = "macos")]
fn installed_memory() -> Option<u64> {
    let mut bytes: u64 = 0;
    let mut size = size_of::<u64>();
    // SAFETY: hw.memsize is a u64, and `size` holds the buffer's length.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0).then_some(bytes)
}

#[cfg(not(target_os = "macos"))]
fn installed_memory() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn footprint() -> Option<(u64, u64)> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: RUSAGE_INFO_V4 fills a rusage_info_v4.
    let status = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast(),
        )
    };
    // SAFETY: proc_pid_rusage initialized it when it returned 0.
    (status == 0).then(|| {
        let usage = unsafe { usage.assume_init() };
        (
            usage.ri_phys_footprint,
            usage.ri_lifetime_max_phys_footprint,
        )
    })
}

#[cfg(not(target_os = "macos"))]
fn footprint() -> Option<(u64, u64)> {
    None
}
