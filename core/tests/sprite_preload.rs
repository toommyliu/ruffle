use ruffle_core::PlayerBuilder;
use ruffle_core::limits::ExecutionLimit;
use ruffle_core::string::WStr;
use ruffle_core::tag_utils::SwfMovie;
use swf::avm1::{types::Action, write::Writer};
use swf::{FrameLabel, Header, Sprite, SwfStr, Tag};

#[test]
fn sprite_instances_created_during_preload() {
    let mut actions = Vec::new();
    let mut writer = Writer::new(&mut actions, 8);
    writer.write_action(&Action::Stop).unwrap();
    writer.write_action(&Action::End).unwrap();

    let sprite = Sprite {
        id: 1,
        num_frames: 2,
        tags: vec![
            Tag::ShowFrame,
            Tag::DoInitAction {
                id: 1,
                action_data: &actions,
            },
            Tag::FrameLabel(FrameLabel {
                label: SwfStr::from_utf8_str("finish"),
                is_anchor: false,
            }),
            Tag::ShowFrame,
        ],
    };
    let mut bytes = Vec::new();
    swf::write_swf(
        &Header {
            num_frames: 1,
            ..Header::default_with_swf_version(8)
        },
        &[Tag::DefineSprite(sprite), Tag::ShowFrame],
        &mut bytes,
    )
    .unwrap();
    let movie = SwfMovie::from_data(&bytes, "file:///sprite.swf".into(), None, None).unwrap();
    let player = PlayerBuilder::new().with_movie(movie).build();
    let mut player = player.lock().unwrap();
    assert!(!player.preload(&mut ExecutionLimit::exhausted()));
    player.mutate_with_update_context(|context| {
        let early = context
            .library
            .library_for_movie(context.root_swf.clone())
            .unwrap()
            .instantiate_by_id(1, context.gc())
            .unwrap()
            .as_movie_clip()
            .unwrap();
        let root = context.stage.root_clip().unwrap().as_movie_clip().unwrap();
        assert_eq!(early.frames_loaded(), 0);
        assert!(!root.preload(context, &mut ExecutionLimit::exhausted()));
        assert_eq!(early.frames_loaded(), 1);
        assert!(root.preload(context, &mut ExecutionLimit::none()));
        assert_eq!(early.frames_loaded(), 2);
        assert!(early.playing());
        assert_eq!(
            early.frame_label_to_number(WStr::from_units(b"finish"), context),
            Some(2)
        );
        let late = context
            .library
            .library_for_movie(context.root_swf.clone())
            .unwrap()
            .instantiate_by_id(1, context.gc())
            .unwrap()
            .as_movie_clip()
            .unwrap();
        assert!(!late.playing());
    });
}
