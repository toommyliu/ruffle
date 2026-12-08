#![cfg(not(target_family = "wasm"))]

use ruffle_core::tag_utils::SwfMovie;
use ruffle_core::{Player, PlayerBuilder};
use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
    RenderBackend, RendererId, ShapeHandle, ShapeHandleImpl, ViewportDimensions,
};
use ruffle_render::bitmap::{
    Bitmap, BitmapHandle, BitmapHandleImpl, BitmapSource, PixelRegion, PixelSnapping, RgbaBufRead,
    SyncHandle,
};
use ruffle_render::commands::{CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::error::Error;
use ruffle_render::filters::Filter;
use ruffle_render::matrix::Matrix;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{DistilledShape, DrawPath};
use ruffle_render::transform::Transform;
use std::any::Any;
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use swf::{Color, FillStyle};

#[derive(Debug)]
struct StrictShape(RendererId);
impl ShapeHandleImpl for StrictShape {}

#[derive(Debug)]
struct StrictBitmap {
    renderer: RendererId,
    width: u32,
    height: u32,
}
impl BitmapHandleImpl for StrictBitmap {}

#[derive(Debug)]
struct StrictSync {
    renderer: RendererId,
    width: u32,
    height: u32,
}
impl SyncHandle for StrictSync {}

struct StrictRenderer {
    id: RendererId,
    dimensions: ViewportDimensions,
}

impl StrictRenderer {
    fn new(dimensions: ViewportDimensions) -> Self {
        Self {
            id: RendererId::next(),
            dimensions,
        }
    }

    fn bitmap<'a>(&self, handle: &'a BitmapHandle) -> &'a StrictBitmap {
        let bitmap = <dyn Any>::downcast_ref::<StrictBitmap>(&*handle.0)
            .expect("a bitmap handle that no strict renderer made");
        assert_eq!(bitmap.renderer, self.id, "a bitmap from another renderer");
        bitmap
    }

    fn shape(&self, handle: &ShapeHandle) {
        let shape = <dyn Any>::downcast_ref::<StrictShape>(&*handle.0)
            .expect("a shape handle that no strict renderer made");
        assert_eq!(shape.0, self.id, "a shape from another renderer");
    }

    fn commands(&self, commands: CommandList) {
        commands.execute(&mut Checker(self));
    }

    fn cache_entries(&self, entries: Vec<BitmapCacheEntry>) {
        for entry in entries {
            self.bitmap(&entry.handle);
            self.commands(entry.commands);
        }
    }

    fn sync(&self, handle: &BitmapHandle) -> Box<dyn SyncHandle> {
        let bitmap = self.bitmap(handle);
        Box::new(StrictSync {
            renderer: self.id,
            width: bitmap.width,
            height: bitmap.height,
        })
    }

    fn new_bitmap(&self, width: u32, height: u32) -> BitmapHandle {
        BitmapHandle(Arc::new(StrictBitmap {
            renderer: self.id,
            width,
            height,
        }))
    }
}

struct Checker<'a>(&'a StrictRenderer);

impl CommandHandler for Checker<'_> {
    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        _transform: Transform,
        _smoothing: bool,
        _pixel_snapping: PixelSnapping,
        _region: PixelRegion,
    ) {
        self.0.bitmap(&bitmap);
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, _transform: Transform) {
        self.0.bitmap(&bitmap);
    }

    fn render_shape(&mut self, shape: ShapeHandle, _transform: Transform) {
        self.0.shape(&shape);
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        self.0.commands(maskee_commands);
        self.0.commands(mask_commands);
    }

    fn draw_rect(&mut self, _color: Color, _matrix: Matrix) {}
    fn draw_line(&mut self, _color: Color, _matrix: Matrix) {}
    fn draw_line_rect(&mut self, _color: Color, _matrix: Matrix) {}
    fn push_mask(&mut self) {}
    fn activate_mask(&mut self) {}
    fn deactivate_mask(&mut self) {}
    fn pop_mask(&mut self) {}

    fn blend(&mut self, commands: CommandList, _blend_mode: RenderBlendMode) {
        self.0.commands(commands);
    }
}

impl RenderBackend for StrictRenderer {
    fn id(&self) -> RendererId {
        self.id
    }

    fn viewport_dimensions(&self) -> ViewportDimensions {
        self.dimensions
    }

    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        self.dimensions = dimensions;
    }

    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        for path in &shape.paths {
            let style = match path {
                DrawPath::Fill { style, .. } => *style,
                DrawPath::Stroke { style, .. } => style.fill_style(),
            };
            if let FillStyle::Bitmap { id, .. } = style
                && let Some(bitmap) = bitmap_source.bitmap_handle(*id, self)
            {
                self.bitmap(&bitmap);
            }
        }
        ShapeHandle(Arc::new(StrictShape(self.id)))
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
        _quality: StageQuality,
        _bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        self.commands(commands);
        self.cache_entries(cache_entries);
        Some(self.sync(&handle))
    }

    fn apply_filter(
        &mut self,
        source: BitmapHandle,
        _source_point: (u32, u32),
        _source_size: (u32, u32),
        destination: BitmapHandle,
        _dest_point: (i32, i32),
        _filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        self.bitmap(&source);
        Some(self.sync(&destination))
    }

    fn is_offscreen_supported(&self) -> bool {
        true
    }

    fn submit_frame(
        &mut self,
        _clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) {
        self.commands(commands);
        self.cache_entries(cache_entries);
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        Ok(self.new_bitmap(width.get(), height.get()))
    }

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
        Ok(self.new_bitmap(bitmap.width(), bitmap.height()))
    }

    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        _bitmap: Bitmap<'_>,
        _region: PixelRegion,
    ) -> Result<(), Error> {
        self.bitmap(handle);
        Ok(())
    }

    fn create_context3d(
        &mut self,
        _profile: Context3DProfile,
    ) -> Result<Box<dyn Context3D>, Error> {
        Err(Error::Unimplemented("createContext3D".into()))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        Cow::Borrowed("Renderer: Strict")
    }

    fn name(&self) -> &'static str {
        "strict"
    }

    fn set_quality(&mut self, _quality: StageQuality) {}

    fn compile_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error> {
        Err(Error::Unimplemented("Pixel bender shader".into()))
    }

    fn run_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShaderHandle,
        _arguments: &[PixelBenderShaderArgument],
        _target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error> {
        Err(Error::Unimplemented("Pixel bender shader".into()))
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), Error> {
        let sync = <dyn Any>::downcast_ref::<StrictSync>(&*handle)
            .expect("a sync handle that no strict renderer made");
        assert_eq!(
            sync.renderer, self.id,
            "a sync handle from another renderer"
        );
        let pixels = vec![0; sync.width as usize * sync.height as usize * 4];
        with_rgba(&pixels, sync.width * 4);
        Ok(())
    }
}

const DIMENSIONS: ViewportDimensions = ViewportDimensions {
    width: 550,
    height: 400,
    scale_factor: 1.0,
};

fn play(player: &Arc<Mutex<Player>>, frames: usize) {
    let mut player = player.lock().unwrap();
    for _ in 0..frames {
        player.run_frame();
        player.render();
    }
}

fn swap_while_playing(path: &Path) {
    let Ok(data) = std::fs::read(path) else {
        return;
    };
    let Ok(movie) = SwfMovie::from_data(&data, format!("file://{}", path.display()), None, None)
    else {
        return;
    };
    let player = PlayerBuilder::new()
        .with_renderer(StrictRenderer::new(DIMENSIONS))
        .with_movie(movie)
        .with_autoplay(true)
        .with_max_execution_duration(Duration::from_secs(5))
        .build();
    play(&player, 6);
    for _ in 0..3 {
        player
            .lock()
            .unwrap()
            .replace_renderer(Box::new(StrictRenderer::new(DIMENSIONS)));
        play(&player, 4);
    }
}

fn movies() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/tests/swfs");
    let wanted = |name: &str| {
        [
            "bitmap", "bmd", "draw", "graphics", "cache", "morph", "text", "font", "scale9",
            "filter", "blend", "mask",
        ]
        .iter()
        .any(|part| name.contains(part))
    };
    let mut movies = Vec::new();
    for group in ["avm1", "avm2", "visual"] {
        let Ok(tests) = std::fs::read_dir(root.join(group)) else {
            continue;
        };
        for test in tests.flatten() {
            let name = test.file_name().to_string_lossy().to_lowercase();
            if (group == "visual" || wanted(&name)) && !name.contains("pixelbender") {
                movies.push(test.path().join("test.swf"));
            }
        }
    }
    movies.sort();
    movies
}

#[test]
fn a_replaced_renderer_never_receives_another_renderers_handles() {
    let movies = movies();
    assert!(
        movies.len() > 100,
        "found only {} test movies",
        movies.len()
    );
    for movie in &movies {
        eprintln!("{}", movie.display());
        swap_while_playing(movie);
    }
}
