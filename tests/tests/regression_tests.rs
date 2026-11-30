//! Tests running SWFs in a headless Ruffle instance.
//!
//! Trace output can be compared with correct output from the official Flash Player.

use crate::environment::NativeEnvironment;
use crate::external_interface::tests::{
    external_interface_avm1, external_interface_avm2, external_interface_callback_result,
};
use crate::shared_object::{shared_object_avm1, shared_object_avm2, shared_object_self_ref_avm1};
use anyhow::Context;
use clap::Parser;
use libtest_mimic::{Arguments, Trial};
use ruffle_fs_tests_runner::FsTestsRunner;
use ruffle_test_framework::environment::CompileMode;
use ruffle_test_framework::options::TestOptions;
use ruffle_test_framework::runner::TestStatus;
use ruffle_test_framework::test::Test;
use ruffle_test_framework::vfs::VfsPath;
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::sleep;

mod environment;
mod external_interface;
mod shared_object;

const TEST_TOML_NAME: &str = "test.toml";

/// CLI options for running Ruffle tests, separate from cargo test's interface.
#[derive(Parser, Debug, Clone)]
struct RuffleTestOpts {
    /// Ignore tests that are known to be failing
    #[clap(long, action)]
    ignore_known_failures: bool,

    /// Ignore tests that are known to be failing
    #[clap(long, default_value = "compile-silently")]
    compile_mode: CompileMode,
}

fn main() {
    let default_log_filter = default_log_filter();

    let _ = env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or(&default_log_filter),
    )
    .format_timestamp(None)
    .is_test(true)
    .try_init();

    let subscriber = tracing_subscriber::fmt::Subscriber::builder()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_log_filter)),
        )
        .finish();
    // Ignore error if it's already been set
    let _ = tracing::subscriber::set_global_default(subscriber);

    let ruffle_test_opts = match std::env::var("RUFFLE_TEST_OPTS") {
        Ok(val) => val,
        Err(std::env::VarError::NotPresent) => "".to_owned(),
        e @ Err(_) => panic!("{e:?}"),
    };
    let ruffle_test_opts = RuffleTestOpts::parse_from(
        // The first argument is the name of the executable, in our case pass
        // the variable name in order to show the proper help message.
        std::iter::once("RUFFLE_TEST_OPTS=")
            .chain(ruffle_test_opts.split(" ").filter(|s| !s.is_empty())),
    );

    let env = Arc::new(NativeEnvironment::new(ruffle_test_opts.compile_mode));

    let mut runner = FsTestsRunner::new();
    let is_listing_only = Arguments::from_args().list;

    let env_clone = env.clone();
    runner
        .with_args_from_libtest_mimic()
        .with_descriptor_name(Cow::Borrowed(TEST_TOML_NAME))
        .with_root_dir(PathBuf::from("tests/swfs"))
        .with_test_loader(Box::new(move |params, register_trial| {
            for test in load_test_dir(&params.test_dir, params.test_name) {
                let trial = trial_for_test(&env_clone, &ruffle_test_opts, test, is_listing_only);
                register_trial(trial);
            }
        }))
        .sorted_by_name();

    // Manual tests here, since #[test] doesn't work once we use our own test harness
    let env_clone = env.clone();
    runner.with_additional_test(Trial::test("shared_object_avm1", move || {
        shared_object_avm1(&*env_clone)
    }));

    let env_clone = env.clone();
    runner.with_additional_test(Trial::test("shared_object_self_ref_avm1", move || {
        shared_object_self_ref_avm1(&*env_clone)
    }));

    let env_clone = env.clone();
    runner.with_additional_test(Trial::test("shared_object_avm2", move || {
        shared_object_avm2(&*env_clone)
    }));

    let env_clone = env.clone();
    runner.with_additional_test(Trial::test("external_interface_avm1", move || {
        external_interface_avm1(&*env_clone)
    }));

    let env_clone = env.clone();
    runner.with_additional_test(Trial::test("external_interface_avm2", move || {
        external_interface_avm2(&*env_clone)
    }));

    for vm in ["avm1", "avm2"] {
        let env_clone = env.clone();
        runner.with_additional_test(Trial::test(
            format!("external_interface_callback_result_{vm}"),
            move || external_interface_callback_result(&*env_clone, vm),
        ));
    }

    #[cfg(feature = "imgtests")]
    {
        let clip_env = env.clone();
        runner.with_additional_test(Trial::ignorable_test(
            "cache_as_bitmap_clipped_glow",
            move || clipped_glow(&clip_env),
        ));
        let env = env.clone();
        runner.with_additional_test(Trial::ignorable_test(
            "memory_pressure_cached_masks",
            move || memory_pressure_cached_masks(&env),
        ));
    }

    let conclusion = runner.run();

    // Workaround for shutdown races on slow / software GPU drivers; see
    // `NativeEnvironment::flush_gpu_with_timeout`.
    env.flush_gpu_with_timeout(std::time::Duration::from_secs(15));

    conclusion.exit()
}

#[cfg(feature = "imgtests")]
fn clipped_glow(
    env: &NativeEnvironment,
) -> Result<libtest_mimic::Completion, libtest_mimic::Failed> {
    use image::GenericImageView;
    use libtest_mimic::Completion;
    use ruffle_core::focus_tracker::TDisplayObject;
    use ruffle_core::limits::ExecutionLimit;
    use ruffle_core::tag_utils::SwfMovie;
    use ruffle_core::{PlayerBuilder, StageAlign, StageScaleMode, swf};
    use ruffle_test_framework::environment::Environment;

    let mut reference = Vec::new();
    for (width, height) in [(2048, 1536), (64, 40)] {
        let Some((capture, renderer)) = env.create_renderer(width, height) else {
            return Ok(Completion::ignored_with("No renderer available"));
        };
        let movie = SwfMovie::from_data(
            include_bytes!("swfs/visual/simple_shapes/overlaps/test.swf"),
            "file:///test.swf".to_string(),
            None,
            None,
        )?;
        let player = PlayerBuilder::new()
            .with_boxed_renderer(renderer)
            .with_viewport_dimensions(width, height, 1.0)
            .with_scale_mode(StageScaleMode::NoScale, true)
            .with_align(StageAlign::TOP | StageAlign::LEFT, true)
            .with_movie(movie)
            .build();
        let mut player = player.lock().unwrap();
        assert!(player.preload(&mut ExecutionLimit::none()));
        player.run_frame();
        player.mutate_with_update_context(|context| {
            let root = context.stage.root_clip().unwrap();
            let mut matrix = root.base().matrix();
            matrix.a = 4.0;
            matrix.d = 4.0;
            matrix.ty = swf::Twips::from_pixels(-250.5);
            root.set_matrix(matrix);
            let filter = swf::Filter::GlowFilter(Box::new(swf::GlowFilter {
                color: swf::Color::RED,
                blur_x: swf::Fixed16::from_f32(16.0),
                blur_y: swf::Fixed16::from_f32(16.0),
                strength: swf::Fixed8::ONE,
                flags: swf::GlowFilterFlags::from_passes(2)
                    | swf::GlowFilterFlags::COMPOSITE_SOURCE,
            }));
            root.set_filters(Box::new([(&filter).into()]));
        });
        for (i, x) in [
            -250.5, -251.5, -291.5, -325.5, -350.5, -445.5, -500.5, -1550.5, -250.5,
        ]
        .into_iter()
        .enumerate()
        {
            player.mutate_with_update_context(|context| {
                context
                    .stage
                    .root_clip()
                    .unwrap()
                    .set_x(swf::Twips::from_pixels(x));
            });
            player.render();
            let image = capture
                .capture(player.renderer_mut())
                .view(0, 0, 64, 40)
                .to_image();
            if width == 2048 {
                reference.push(image);
            } else {
                for (px, py, pixel) in image.enumerate_pixels() {
                    assert_eq!(
                        pixel,
                        reference[i].get_pixel(px, py),
                        "Glow at ({px}, {py}) with x={x}"
                    );
                }
            }
        }
    }
    assert!(reference[0] != reference[1]);
    Ok(Completion::Completed)
}

#[cfg(feature = "imgtests")]
fn memory_pressure_cached_masks(
    env: &NativeEnvironment,
) -> Result<libtest_mimic::Completion, libtest_mimic::Failed> {
    use libtest_mimic::Completion;
    use ruffle_core::PlayerBuilder;
    use ruffle_core::focus_tracker::{TDisplayObject, TDisplayObjectContainer};
    use ruffle_core::limits::ExecutionLimit;
    use ruffle_core::tag_utils::SwfMovie;
    use ruffle_test_framework::environment::Environment;

    let Some((capture, renderer)) = env.create_renderer(80, 40) else {
        return Ok(Completion::ignored_with("No renderer available"));
    };
    let movie = SwfMovie::from_data(
        include_bytes!("swfs/visual/cache_as_bitmap/cab_mask_filters/test.swf"),
        "file:///test.swf".to_string(),
        None,
        None,
    )?;
    let player = PlayerBuilder::new()
        .with_boxed_renderer(renderer)
        .with_viewport_dimensions(80, 40, 1.0)
        .with_movie(movie)
        .build();
    let mut player = player.lock().unwrap();
    assert!(player.preload(&mut ExecutionLimit::none()));
    player.run_frame();
    player.mutate_with_update_context(|context| {
        let root = context.stage.root_clip().unwrap().as_container().unwrap();
        for object in root.iter_render_list() {
            if object.is_bitmap_cached_preference() && object.masker().is_some() {
                object.set_opaque_background(Some(ruffle_core::Color::RED));
            }
        }
    });
    player.render();
    let expected = capture.capture(player.renderer_mut());
    assert!(expected.pixels().any(|p| p != expected.get_pixel(0, 0)));

    for pressure in [true, true, false] {
        player.set_memory_pressure(pressure);
        player.render();
        let actual = capture.capture(player.renderer_mut());
        assert!(actual == expected, "Image changed with pressure={pressure}");
    }
    Ok(Completion::Completed)
}

/// The default filter used when `RUST_LOG` isn't set.
fn default_log_filter() -> String {
    // Silence non-errors.
    let mut filter = "error".to_owned();

    // We don't have access to device fonts in tests, so font errors are expected.
    filter.push_str(",ruffle_core::html::layout=off");

    filter
}

fn load_test_dir<'a>(test_dir: &'a VfsPath, name: &'a str) -> impl Iterator<Item = Test> + 'a {
    let options = TestOptions::read_with_subtests(&test_dir.join("test.toml").unwrap())
        .with_context(|| format!("Couldn't load test options for test {name}"))
        .unwrap();
    options.into_iter().map(move |opts| {
        Test::from_options(opts, test_dir.to_owned(), name.to_owned())
            .with_context(|| format!("Couldn't create test {name}"))
            .unwrap()
    })
}

fn trial_for_test(
    env: &Arc<NativeEnvironment>,
    opts: &RuffleTestOpts,
    test: Test,
    list_only: bool,
) -> Trial {
    let ignore = !test.should_run(opts.ignore_known_failures, !list_only, env.as_ref());

    // Put extra info into the test 'kind' instead of appending it to the test name,
    // to not break `cargo test some/test -- --exact` and `cargo test -- --list`.
    let mut test_kind = String::new();
    if test.options.has_known_failure() {
        test_kind.push('!');
    }
    if let Some(name) = &test.options.subtest_name {
        test_kind.push_str(name);
    }

    let env = env.clone();

    let trial = Trial::test(test.name.clone(), move || {
        let mut runner = test.create_test_runner(env.as_ref())?;

        loop {
            match runner.tick()? {
                TestStatus::Continue => (),
                TestStatus::Sleep(duration) => sleep(duration),
                TestStatus::Finished => break Ok(()),
            }
        }
    });

    trial.with_ignored_flag(ignore).with_kind(test_kind)
}
