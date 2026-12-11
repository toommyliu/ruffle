use super::chunk::{Chunk, ChunkBlendMode, DrawCommand, DrawMaterial, DrawTexture, LayerRect};
use super::mask::{MaskMode, MaskState};
use super::target::PoolOrArcTexture;
use crate::backend::RenderTargetMode;
use crate::blend::{BlendType, ComplexBlend, DirectBlend};
use crate::buffer_pool::{FrameUploads, TexturePool};
use crate::mesh::{DrawType, Mesh, as_mesh};
use crate::surface::Surface;
use crate::surface::buffers::{
    ChunkBufferBuilder, ChunkBuffers, DrawBuffers, DrawOffsets, DrawVertices,
};
use crate::surface::target::CommandTarget;
use crate::{Descriptors, PosUvVertex, as_texture};
use ruffle_render::backend::ShapeHandle;
use ruffle_render::bitmap::{BitmapHandle, PixelRegion, PixelSnapping};
use ruffle_render::commands::{Command, CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::lines::{emulate_line, emulate_line_rect};
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;
use ruffle_render::transform::Transform;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::mem;
use std::sync::Arc;
use swf::{BlendMode, Color, ColorTransform, Twips};
use wgpu::Backend;
use wgpu_profiler::Scope;

#[derive(Default)]
pub struct ChunkLists {
    pub chunks: Vec<Chunk>,
    pub commands: Vec<DrawCommand>,
    pub buffers: ChunkBufferBuilder,
}

impl ChunkLists {
    fn lengths(&self) -> ListLengths {
        ListLengths {
            commands: self.commands.len(),
            transforms: self.buffers.transforms.len(),
            quads: self.buffers.quads.len(),
        }
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        self.commands.clear();
        self.buffers.clear();
    }
}

#[derive(Clone, Copy, Default)]
struct ListLengths {
    commands: usize,
    transforms: usize,
    quads: usize,
}

#[derive(Copy, Clone)]
pub enum LayerRef<'a> {
    None,
    Current,
    Parent(&'a CommandTarget),
}

#[derive(Clone, Copy)]
struct Footprint {
    region: PixelRegion,
    reads_below: bool,
}

#[derive(Clone)]
enum PendingGeometry {
    Quad {
        vertices: DrawVertices,
        material: DrawMaterial,
    },
    Shape {
        shape: ShapeHandle,
        blend: DirectBlend,
        stencil: bool,
    },
}

struct PendingDraw {
    transform: Transform,
    geometry: PendingGeometry,
    scissor: Option<PixelRegion>,
}

const LAYER_SIZE_STEP: u32 = 64;

const LAYER_ATLAS_SIZE: u32 = 1024;

struct AtlasCandidate<'a> {
    index: usize,
    rect: LayerRect,
    footprint: PixelRegion,
    blend: DirectBlend,
    content: &'a mut CommandList,
}

struct PlacedLayer {
    index: usize,
    rect: LayerRect,
    footprint: PixelRegion,
    blend: DirectBlend,
    content: CommandList,
    slot: (u32, u32),
}

struct AtlasLayer {
    texture: Arc<PoolOrArcTexture>,
    binds: wgpu::BindGroup,
    size: (u32, u32),
    slot: (u32, u32),
    rect: LayerRect,
    footprint: PixelRegion,
    blend: DirectBlend,
}

fn reads_other_layers(commands: &CommandList) -> bool {
    commands.commands.iter().any(|command| match command {
        Command::Blend(inner, mode) => {
            matches!(
                mode,
                RenderBlendMode::Builtin(BlendMode::Alpha | BlendMode::Erase)
            ) || reads_other_layers(inner)
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => reads_other_layers(maskee_commands) || reads_other_layers(mask_commands),
        _ => false,
    })
}

fn translate_commands(commands: &mut CommandList, dx: Twips, dy: Twips) {
    for command in &mut commands.commands {
        match command {
            Command::RenderBitmap { transform, .. }
            | Command::RenderShape { transform, .. }
            | Command::RenderStage3D { transform, .. } => {
                transform.matrix.tx += dx;
                transform.matrix.ty += dy;
            }
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => {
                matrix.tx += dx;
                matrix.ty += dy;
            }
            Command::Blend(inner, _) => translate_commands(inner, dx, dy),
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                translate_commands(maskee_commands, dx, dy);
                translate_commands(mask_commands, dx, dy);
            }
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
}

const BATCH_TILE_SIZE: u32 = 16;

/// A part costs a draw and scissor changes. Splits that lower a part by fewer levels than this
/// were half of all splits in AQW and saved no passes measurably.
const MIN_SPLIT_GAIN: u16 = 8;

fn shrink_to_last_use<T>(vec: &mut Vec<T>, used: usize) {
    if vec.capacity() > 2 * used {
        vec.shrink_to(used);
    }
}

/// A draw goes one level above every earlier draw it overlaps if it reads
/// what's below, and at the highest of their levels otherwise. Emitting the
/// draws level by level then renders the same image as drawing them in order.
#[derive(Default)]
pub struct DrawBatch {
    tiles: Vec<u16>,
    columns: u32,
    tiles_size: (u32, u32),
    /// Levels past `used` are empty, kept with their vectors for later batches.
    levels: Vec<BatchLevel>,
    used: usize,
    /// The most levels any of the frame's flushes used.
    peak_levels: usize,
    spare_masked: Vec<Vec<MaskedItem>>,
    tile_levels: Vec<u16>,
    /// The highest level and the sum of levels of each tile column, then each tile row, of a draw.
    lines: Vec<(u16, u32)>,
    /// The highest level of each tile line and every line after it.
    lines_after: Vec<u16>,
    /// Until a draw reads below, every draw goes in level 0 in order, and only its regions are
    /// kept, to raise the tiles if one does.
    tracking: bool,
    in_order: Vec<PixelRegion>,
}

#[derive(Default)]
struct BatchLevel {
    copies: Vec<PixelRegion>,
    items: Vec<BatchItem>,
    /// The most items any of the frame's flushes put here.
    peak: usize,
}

enum BatchItem {
    Draw(PendingDraw),
    Blend(Chunk),
    /// Everything from a `push_mask` with no mask active to its `pop_mask`.
    /// It stays together and in order, and leaves the stencil buffer as it
    /// found it, so it can move like a single draw.
    Masked(Vec<MaskedItem>),
}

enum MaskedItem {
    Draw(PendingDraw),
    Mask(DrawCommand),
    Copy(PixelRegion),
    Blend(Chunk),
}

#[derive(Default)]
struct MaskedBlock {
    items: Vec<MaskedItem>,
    regions: Vec<PixelRegion>,
    reads_below: bool,
}

impl DrawBatch {
    fn add(
        &mut self,
        width: u32,
        height: u32,
        regions: &[PixelRegion],
        reads_below: bool,
        copy: Option<PixelRegion>,
        item: BatchItem,
    ) {
        if !self.tracking {
            if !reads_below {
                self.in_order
                    .extend(regions.iter().filter(|region| !region.is_empty()));
                self.use_levels(1);
                self.levels[0].items.push(item);
                return;
            }
            self.start_tracking(width, height);
        }
        let columns = self.columns as usize;
        let rows = |region: &PixelRegion| {
            let first = (region.x_min / BATCH_TILE_SIZE) as usize;
            let last = ((region.x_max - 1) / BATCH_TILE_SIZE) as usize;
            ((region.y_min / BATCH_TILE_SIZE) as usize
                ..=((region.y_max - 1) / BATCH_TILE_SIZE) as usize)
                .map(move |row| row * columns + first..=row * columns + last)
        };
        if let ([region], BatchItem::Draw(draw)) = (regions, &item)
            && !region.is_empty()
            && !matches!(
                draw.geometry,
                PendingGeometry::Quad {
                    material: DrawMaterial::AlphaMask { .. },
                    ..
                }
            )
        {
            return self.add_draw_by_tiles(*region, reads_below, item);
        }
        let touched = || regions.iter().filter(|region| !region.is_empty());
        let mut top = None;
        for region in touched() {
            for row in rows(region) {
                let row_top = self.tiles[row].iter().fold(0, |top, &tile| top.max(tile));
                top = top.max(Some(row_top));
            }
        }
        let level = match top {
            None => 0,
            Some(top) if reads_below => top,
            Some(top) => top.saturating_sub(1),
        };
        for region in touched() {
            for row in rows(region) {
                for tile in &mut self.tiles[row] {
                    *tile = (*tile).max(level + 1);
                }
            }
        }
        let level = usize::from(level);
        self.use_levels(level + 1);
        let entry = &mut self.levels[level];
        entry
            .copies
            .extend(copy.filter(|region| !region.is_empty()));
        entry.items.push(item);
    }

    fn use_levels(&mut self, count: usize) {
        if self.levels.len() < count {
            self.levels.resize_with(count, Default::default);
        }
        self.used = self.used.max(count);
    }

    fn start_tracking(&mut self, width: u32, height: u32) {
        if self.tiles_size != (width, height) || self.tiles.is_empty() {
            self.columns = width.div_ceil(BATCH_TILE_SIZE).max(1);
            let rows = height.div_ceil(BATCH_TILE_SIZE).max(1);
            self.tiles.clear();
            self.tiles.resize((self.columns * rows) as usize, 0);
            self.tiles_size = (width, height);
        }
        let columns = self.columns as usize;
        for region in self.in_order.drain(..) {
            let (x0, x1) = (
                region.x_min / BATCH_TILE_SIZE,
                (region.x_max - 1) / BATCH_TILE_SIZE,
            );
            for row in region.y_min / BATCH_TILE_SIZE..=(region.y_max - 1) / BATCH_TILE_SIZE {
                let row = row as usize * columns;
                self.tiles[row + x0 as usize..=row + x1 as usize].fill(1);
            }
        }
        self.tracking = true;
    }

    /// A draw only has to follow the earlier draws in the tiles it shares with them. Where those
    /// tiles sit higher on one side of it, the draw goes in as two parts split between its tile
    /// columns or rows, each at the level its own tiles need, drawn with a scissor.
    fn add_draw_by_tiles(&mut self, region: PixelRegion, reads_below: bool, item: BatchItem) {
        let columns = self.columns as usize;
        let tile = |n: u32| (n / BATCH_TILE_SIZE) as usize;
        let (x0, x1) = (tile(region.x_min), tile(region.x_max - 1));
        let (y0, y1) = (tile(region.y_min), tile(region.y_max - 1));
        let (width, height) = (x1 - x0 + 1, y1 - y0 + 1);
        let rows = || (y0..=y1).map(|row| row * columns + x0..=row * columns + x1);
        let (mut lowest, mut highest) = (u16::MAX, 0);
        for row in rows() {
            for &top in &self.tiles[row] {
                lowest = lowest.min(top);
                highest = highest.max(top);
            }
        }
        let level = |top: u16| {
            if reads_below {
                top
            } else {
                top.saturating_sub(1)
            }
        };
        let (low, high) = (level(lowest), level(highest));

        let mut best = None;
        if high - low >= MIN_SPLIT_GAIN {
            let mut tile_levels = mem::take(&mut self.tile_levels);
            tile_levels.clear();
            for row in rows() {
                tile_levels.extend(self.tiles[row].iter().map(|&top| level(top)));
            }
            let (lines, after_max) = (&mut self.lines, &mut self.lines_after);
            lines.clear();
            lines.resize(width + height, (0, 0));
            for (i, &level) in tile_levels.iter().enumerate() {
                for line in [i % width, width + i / width] {
                    let (max, sum) = &mut lines[line];
                    *max = (*max).max(level);
                    *sum += u32::from(level);
                }
            }
            let total = tile_levels
                .iter()
                .map(|&level| u32::from(level))
                .sum::<u32>();
            let mut best_excess = u32::from(high) * tile_levels.len() as u32 - total;
            for (vertical, lines, per_line) in [
                (true, &lines[..width], height as u32),
                (false, &lines[width..], width as u32),
            ] {
                after_max.clear();
                after_max.resize(lines.len() + 1, 0);
                for i in (0..lines.len()).rev() {
                    after_max[i] = after_max[i + 1].max(lines[i].0);
                }
                let (mut before_max, mut before_sum) = (0, 0);
                for cut in 1..lines.len() {
                    before_max = before_max.max(lines[cut - 1].0);
                    before_sum += lines[cut - 1].1;
                    let excess = u32::from(before_max) * per_line * cut as u32 - before_sum
                        + u32::from(after_max[cut]) * per_line * (lines.len() - cut) as u32
                        - (total - before_sum);
                    let gain = high - before_max.min(after_max[cut]);
                    if excess < best_excess && gain >= MIN_SPLIT_GAIN {
                        best_excess = excess;
                        best = Some((vertical, cut, before_max, after_max[cut]));
                    }
                }
            }
            self.tile_levels = tile_levels;
        }

        let raise = |tiles: &mut [u16], level: u16| {
            for tile in tiles {
                *tile = (*tile).max(level + 1);
            }
        };
        for (row_index, row) in rows().enumerate() {
            let tiles = &mut self.tiles[row];
            match best {
                None => raise(tiles, high),
                Some((true, cut, before, after)) => {
                    let (first, second) = tiles.split_at_mut(cut);
                    raise(first, before);
                    raise(second, after);
                }
                Some((false, cut, before, after)) => {
                    raise(tiles, if row_index < cut { before } else { after });
                }
            }
        }

        self.use_levels(usize::from(high) + 1);
        let (Some((vertical, cut, before, after)), BatchItem::Draw(draw)) = (best, &item) else {
            let entry = &mut self.levels[usize::from(high)];
            entry.copies.extend(reads_below.then_some(region));
            entry.items.push(item);
            return;
        };
        let size = BATCH_TILE_SIZE;
        let split = if vertical {
            ((x0 + cut) as u32 * size).clamp(region.x_min, region.x_max)
        } else {
            ((y0 + cut) as u32 * size).clamp(region.y_min, region.y_max)
        };
        let (first, second) = if vertical {
            (
                PixelRegion {
                    x_max: split,
                    ..region
                },
                PixelRegion {
                    x_min: split,
                    ..region
                },
            )
        } else {
            (
                PixelRegion {
                    y_max: split,
                    ..region
                },
                PixelRegion {
                    y_min: split,
                    ..region
                },
            )
        };
        for (part, level) in [(first, before), (second, after)] {
            let entry = &mut self.levels[usize::from(level)];
            entry.copies.extend(reads_below.then_some(part));
            entry.items.push(BatchItem::Draw(PendingDraw {
                transform: draw.transform.clone(),
                geometry: draw.geometry.clone(),
                scissor: Some(part),
            }));
        }
    }

    /// The batch's levels and how many are in use. The levels go back with `return_levels` once
    /// emptied, so their vectors serve the next batch.
    fn take_levels(&mut self) -> (Vec<BatchLevel>, usize) {
        if mem::take(&mut self.tracking) {
            self.tiles.fill(0);
        }
        self.in_order.clear();
        (mem::take(&mut self.levels), mem::take(&mut self.used))
    }

    fn return_levels(&mut self, levels: Vec<BatchLevel>) {
        self.levels = levels;
    }

    /// Every surface at a nesting depth shares a batch, so its vectors are sized to the frame's
    /// largest use rather than to whichever surface flushed last.
    pub fn end_frame(&mut self) {
        self.levels.truncate(mem::take(&mut self.peak_levels));
        for level in &mut self.levels {
            shrink_to_last_use(&mut level.items, mem::take(&mut level.peak));
        }
    }

    fn masked_block(&mut self) -> MaskedBlock {
        MaskedBlock {
            items: self.spare_masked.pop().unwrap_or_default(),
            ..Default::default()
        }
    }
}

/// Replaces every blend with a RenderBitmap, with the subcommands rendered out to a temporary texture
/// Every complex blend will be its own item, but every other draw will be chunked together
#[expect(clippy::too_many_arguments)]
pub fn chunk_blends<'encoder, 'global: 'encoder>(
    commands: CommandList,
    descriptors: &'encoder Descriptors,
    uploads: &'encoder mut FrameUploads,
    chunk_buffers: &'encoder mut ChunkBuffers,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    meshes: &'encoder Vec<Mesh>,
    quality: StageQuality,
    width: u32,
    height: u32,
    nearest_layer: LayerRef,
    texture_pool: &'encoder mut TexturePool,
) -> ChunkLists {
    WgpuCommandHandler::new(
        descriptors,
        uploads,
        chunk_buffers,
        draw_encoder,
        meshes,
        quality,
        width,
        height,
        nearest_layer,
        texture_pool,
    )
    .chunk_blends(commands)
}

struct WgpuCommandHandler<'encoder, 'global: 'encoder> {
    descriptors: &'encoder Descriptors,
    quality: StageQuality,
    width: u32,
    height: u32,
    nearest_layer: LayerRef<'encoder>,
    meshes: &'encoder Vec<Mesh>,
    uploads: &'encoder mut FrameUploads,
    chunk_buffers: &'encoder mut ChunkBuffers,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    texture_pool: &'encoder mut TexturePool,
    emulate_lines: bool,

    lists: ChunkLists,
    chunk_start: ListLengths,
    /// The scissor the chunk being built leaves set, if it isn't the whole target.
    scissor: Option<PixelRegion>,
    needs_stencil: bool,
    mask_state: MaskState,
    stream_draws: bool,
    batch: DrawBatch,
    masked: Option<MaskedBlock>,
    /// One entry for each of the list's blend layers, in order: where its content
    /// was drawn in a shared page, if it was.
    atlas_layers: VecDeque<Option<AtlasLayer>>,
}

impl<'encoder, 'global: 'encoder> WgpuCommandHandler<'encoder, 'global> {
    #[expect(clippy::too_many_arguments)]
    fn new(
        descriptors: &'encoder Descriptors,
        uploads: &'encoder mut FrameUploads,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'encoder Vec<Mesh>,
        quality: StageQuality,
        width: u32,
        height: u32,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> Self {
        // DirectX does support drawing lines, but it's very inconsistent.
        // With MSAA, lines have 1.4px thickness, which makes them too thick.
        // Without MSAA, lines have 1px thickness, but their placement is sometimes off.
        let emulate_lines = descriptors.backend == Backend::Dx12;

        let lists = chunk_buffers.take_lists();
        Self {
            descriptors,
            quality,
            width,
            height,
            nearest_layer,
            meshes,
            uploads,
            chunk_buffers,
            draw_encoder,
            texture_pool,
            emulate_lines,

            lists,
            chunk_start: ListLengths::default(),
            scissor: None,
            needs_stencil: false,
            mask_state: MaskState::empty(),
            stream_draws: descriptors.fetch_blend.is_some() && !crate::stats::sequential_draws(),
            batch: DrawBatch::default(),
            masked: None,
            atlas_layers: VecDeque::new(),
        }
    }

    fn chunk_blends(&mut self, mut commands: CommandList) -> ChunkLists {
        self.draw_layer_atlas(&mut commands);
        if !self.stream_draws {
            self.batch = self.chunk_buffers.take_batch();
        }
        commands.execute(self);
        if !self.stream_draws {
            self.finish_masked_block();
            self.flush_batch();
            self.chunk_buffers.return_batch(mem::take(&mut self.batch));
        }
        self.flush_current();
        mem::take(&mut self.lists)
    }

    fn flush_batch(&mut self) {
        let (mut levels, used) = self.batch.take_levels();
        for level in &mut levels[..used] {
            if !level.copies.is_empty() {
                self.flush_current();
                self.lists.chunks.push(Chunk::CopyParent {
                    regions: mem::take(&mut level.copies),
                });
            }
            let level_len = level.items.len();
            for item in level.items.drain(..) {
                match item {
                    BatchItem::Draw(draw) => self.push_pending(draw),
                    BatchItem::Blend(chunk) => {
                        self.flush_current();
                        self.lists.chunks.push(chunk);
                    }
                    BatchItem::Masked(mut items) => {
                        self.needs_stencil = true;
                        let masked_len = items.len();
                        for item in items.drain(..) {
                            match item {
                                MaskedItem::Draw(draw) => self.push_pending(draw),
                                MaskedItem::Mask(command) => {
                                    self.set_scissor(None);
                                    self.push_command(command);
                                }
                                MaskedItem::Copy(region) => {
                                    self.flush_current();
                                    self.lists.chunks.push(Chunk::CopyParent {
                                        regions: vec![region],
                                    });
                                }
                                MaskedItem::Blend(chunk) => {
                                    self.flush_current();
                                    self.lists.chunks.push(chunk);
                                }
                            }
                        }
                        shrink_to_last_use(&mut items, masked_len);
                        self.batch.spare_masked.push(items);
                    }
                }
            }
            level.peak = level.peak.max(level_len);
        }
        self.batch.peak_levels = self.batch.peak_levels.max(used);
        self.batch.return_levels(levels);
    }

    fn push_pending(&mut self, draw: PendingDraw) {
        if !self
            .lists
            .buffers
            .transform_fits(self.chunk_buffers, self.chunk_start.transforms)
        {
            self.flush_current();
        }
        let instance = self
            .lists
            .buffers
            .add_transform(self.chunk_start.transforms, draw.transform);
        self.set_scissor(draw.scissor);
        match draw.geometry {
            PendingGeometry::Quad { vertices, material } => {
                let offsets = self.lists.buffers.add_draw(
                    self.chunk_start.quads,
                    instance,
                    &self.descriptors.quad,
                    vertices,
                );
                self.push_command(DrawCommand::Draw { material, offsets });
            }
            PendingGeometry::Shape {
                shape,
                blend,
                stencil,
            } => {
                for draw in &as_mesh(&shape).draws {
                    let indices = draw.indices_for(stencil);
                    if indices.is_empty() {
                        continue;
                    }
                    let material = match &draw.draw_type {
                        DrawType::Color => DrawMaterial::Color(blend),
                        DrawType::Gradient { bind_group } => DrawMaterial::Gradient {
                            binds: bind_group.clone(),
                            blend,
                        },
                        DrawType::Bitmap { binds } => DrawMaterial::Texture {
                            _texture: None,
                            binds: binds.bind_group.clone(),
                            blend,
                            stage3d: false,
                        },
                    };
                    let offsets = DrawOffsets {
                        instances: instance..instance + 1,
                        vertices: draw.vertices.clone(),
                        indices: indices.clone(),
                        buffers: DrawBuffers::Mesh(shape.clone()),
                    };
                    self.push_command(DrawCommand::Draw { material, offsets });
                }
            }
        }
    }

    fn push_command(&mut self, command: DrawCommand) {
        if !crate::stats::sequential_draws()
            && let Some(previous) = self.lists.commands[self.chunk_start.commands..].last_mut()
            && previous.try_merge(&command)
        {
            return;
        }
        self.lists.commands.push(command);
    }

    fn set_scissor(&mut self, scissor: Option<PixelRegion>) {
        if scissor != self.scissor {
            self.push_command(DrawCommand::Scissor(
                scissor.unwrap_or_else(|| PixelRegion::for_whole_size(self.width, self.height)),
            ));
            self.scissor = scissor;
        }
    }

    fn record_mask(&mut self) {
        let command = DrawCommand::SetMask(self.mask_state);
        if self.stream_draws {
            self.needs_stencil = true;
            self.set_scissor(None);
            self.push_command(command);
            return;
        }
        self.masked
            .get_or_insert_with(|| self.batch.masked_block())
            .items
            .push(MaskedItem::Mask(command));
    }

    fn add_to_batch(
        &mut self,
        width: u32,
        height: u32,
        regions: &[PixelRegion],
        reads_below: bool,
        copy: Option<PixelRegion>,
        item: BatchItem,
    ) {
        self.batch
            .add(width, height, regions, reads_below, copy, item);
        if crate::stats::sequential_draws() {
            self.flush_batch();
        }
    }

    fn finish_masked_block(&mut self) {
        if let Some(block) = self.masked.take() {
            self.add_to_batch(
                self.width,
                self.height,
                &block.regions,
                block.reads_below,
                None,
                BatchItem::Masked(block.items),
            );
        }
    }

    fn layer_rect(
        &self,
        blend_mode: &RenderBlendMode,
        commands: &CommandList,
        footprint: PixelRegion,
    ) -> Option<LayerRect> {
        if footprint.is_empty()
            || matches!(
                blend_mode,
                RenderBlendMode::Shader(_)
                    | RenderBlendMode::Builtin(BlendMode::Alpha | BlendMode::Erase)
            )
            || reads_other_layers(commands)
        {
            return None;
        }
        let round = |n: u32| n.div_ceil(LAYER_SIZE_STEP) * LAYER_SIZE_STEP;
        let (width, height) = (round(footprint.width()), round(footprint.height()));
        if u64::from(width) * u64::from(height) * 2 > u64::from(self.width) * u64::from(self.height)
        {
            return None;
        }
        Some(LayerRect {
            x: footprint.x_min,
            y: footprint.y_min,
            width,
            height,
        })
    }

    fn quad_footprint(&self, matrix: &Matrix) -> Footprint {
        Footprint {
            region: footprint(matrix, UNIT_SQUARE, self.width, self.height),
            reads_below: false,
        }
    }

    fn flush_current(&mut self) {
        let end = self.lists.lengths();
        if end.commands == self.chunk_start.commands {
            return;
        }
        self.scissor = None;
        let start = mem::replace(&mut self.chunk_start, end);
        self.lists.chunks.push(Chunk::Draw {
            commands: start.commands..end.commands,
            needs_stencil: self.needs_stencil,
            transforms: start.transforms..end.transforms,
            quads: start.quads..end.quads,
        });
    }

    fn add_to_current(
        &mut self,
        transform: Transform,
        footprint: impl FnOnce(&Self, &Matrix) -> Footprint,
        geometry: PendingGeometry,
    ) {
        let draw = PendingDraw {
            transform,
            geometry,
            scissor: None,
        };
        if self.stream_draws {
            self.push_pending(draw);
            return;
        }
        let footprint = footprint(self, &draw.transform.matrix);
        if let Some(block) = &mut self.masked {
            block.regions.push(footprint.region);
            block.items.push(MaskedItem::Draw(draw));
        } else {
            let region = footprint.region;
            self.add_to_batch(
                self.width,
                self.height,
                &[region],
                footprint.reads_below,
                footprint.reads_below.then_some(region),
                BatchItem::Draw(draw),
            );
        }
    }

    fn add_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
        blend: DirectBlend,
    ) {
        let texture = as_texture(&bitmap);

        let mut matrix = transform.matrix;
        pixel_snapping.apply(&mut matrix);
        matrix *= Matrix::scale(region.width() as f32, region.height() as f32);

        let vertices = if region
            == PixelRegion::for_whole_size(texture.texture.width(), texture.texture.height())
        {
            DrawVertices::PosUvQuad
        } else {
            let (u0, u1, v0, v1) = (
                region.x_min as f32 / texture.texture.width() as f32,
                region.x_max as f32 / texture.texture.width() as f32,
                region.y_min as f32 / texture.texture.height() as f32,
                region.y_max as f32 / texture.texture.height() as f32,
            );
            DrawVertices::CustomPosUvQuad([
                PosUvVertex::new(0.0, 0.0, u0, v0),
                PosUvVertex::new(1.0, 0.0, u1, v0),
                PosUvVertex::new(1.0, 1.0, u1, v1),
                PosUvVertex::new(0.0, 1.0, u0, v1),
            ])
        };

        let binds = as_texture(&bitmap)
            .bind_group(
                false,
                smoothing,
                &self.descriptors.device,
                &self.descriptors.bind_layouts.bitmap,
                bitmap.clone(),
                &self.descriptors.bitmap_samplers,
            )
            .bind_group
            .clone();
        self.add_to_current(
            Transform {
                matrix,
                ..transform
            },
            |this, matrix| Footprint {
                reads_below: this.reads_below(blend),
                ..this.quad_footprint(matrix)
            },
            PendingGeometry::Quad {
                vertices,
                material: DrawMaterial::Texture {
                    binds,
                    _texture: Some(DrawTexture::Bitmap { _handle: bitmap }),
                    blend,
                    stage3d: false,
                },
            },
        );
    }

    fn add_shape(&mut self, shape: ShapeHandle, transform: Transform, blend: DirectBlend) {
        let mesh = as_mesh(&shape);
        let stencil = matches!(
            self.mask_state.mode,
            MaskMode::DrawMaskStencil | MaskMode::ClearMaskStencil
        );
        if mesh
            .draws
            .iter()
            .all(|draw| draw.indices_for(stencil).is_empty())
        {
            return;
        }
        let bounds = mesh.bounds;
        self.add_to_current(
            transform,
            |this, matrix| Footprint {
                region: footprint(matrix, bounds, this.width, this.height),
                reads_below: this.reads_below(blend),
            },
            PendingGeometry::Shape {
                shape,
                blend,
                stencil,
            },
        );
    }

    fn try_blend_directly(
        &mut self,
        commands: &mut CommandList,
        blend_mode: &RenderBlendMode,
    ) -> bool {
        let Some(blend) = direct_blend(commands, blend_mode) else {
            return false;
        };
        if let DirectBlend::Complex(_) = blend {
            let region = self
                .parent_copy_region(&commands.commands[0])
                .expect("direct_blend checked it");
            crate::stats::count(&crate::stats::BLEND_LAYERS_DIRECT);
            if region.is_empty() {
                return true;
            }
            if self.reads_below(blend)
                && let Some(block) = &mut self.masked
            {
                block.items.push(MaskedItem::Copy(region));
                block.reads_below = true;
            }
        } else {
            crate::stats::count(&crate::stats::BLEND_LAYERS_DIRECT);
        }
        match commands.commands.pop() {
            Some(Command::RenderShape { shape, transform }) => {
                self.add_shape(shape, transform, blend);
            }
            Some(Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                pixel_snapping,
                region,
            }) => {
                self.add_bitmap(bitmap, transform, smoothing, pixel_snapping, region, blend);
            }
            _ => unreachable!("matched above"),
        }
        true
    }

    /// A blend layer whose content can be drawn in a shared page: one that isn't
    /// drawn directly, has a layer of its own size and nothing in its content
    /// that reads or makes other layers. Its footprint must not touch the
    /// target's edge, where it's clipped, so the content stays inside its slot.
    fn atlas_candidate(
        &self,
        commands: &CommandList,
        blend_mode: &RenderBlendMode,
    ) -> Option<(LayerRect, PixelRegion, DirectBlend)> {
        if direct_blend(commands, blend_mode).is_some()
            || commands.commands.iter().any(|command| {
                matches!(
                    command,
                    Command::Blend(..)
                        | Command::RenderAlphaMask { .. }
                        | Command::RenderStage3D { .. }
                )
            })
        {
            return None;
        }
        let blend = DirectBlend::for_layer(blend_mode, false)?;
        let footprint = commands_footprint(commands, self.width, self.height);
        if footprint.x_min == 0
            || footprint.y_min == 0
            || footprint.x_max >= self.width
            || footprint.y_max >= self.height
        {
            return None;
        }
        let rect = self.layer_rect(blend_mode, commands, footprint)?;
        (rect.width <= LAYER_ATLAS_SIZE && rect.height <= LAYER_ATLAS_SIZE)
            .then_some((rect, footprint, blend))
    }

    /// Draws the content of the list's blend layers that can share a page into
    /// as few pages as fit them, so each costs a slot instead of a render pass.
    fn draw_layer_atlas(&mut self, commands: &mut CommandList) {
        let mut candidates = Vec::new();
        for command in &mut commands.commands {
            if let Command::Blend(content, blend_mode) = command {
                if DirectBlend::for_layer(blend_mode, false).is_none() {
                    self.stream_draws = false;
                }
                if let Some((rect, footprint, blend)) = self.atlas_candidate(content, blend_mode) {
                    candidates.push(AtlasCandidate {
                        index: self.atlas_layers.len(),
                        rect,
                        footprint,
                        blend,
                        content,
                    });
                }
                self.atlas_layers.push_back(None);
            }
        }
        if candidates.len() < 2 || crate::stats::sequential_draws() {
            return;
        }
        candidates.sort_by_key(|candidate| Reverse(candidate.rect.height));
        let mut page = Vec::new();
        let (mut x, mut y, mut shelf) = (0, 0, 0);
        for candidate in candidates {
            if x + candidate.rect.width > LAYER_ATLAS_SIZE {
                (x, y, shelf) = (0, y + shelf, 0);
            }
            if y + candidate.rect.height > LAYER_ATLAS_SIZE {
                self.draw_layer_atlas_page(mem::take(&mut page));
                (x, y, shelf) = (0, 0, 0);
            }
            let rect = candidate.rect;
            page.push(PlacedLayer {
                index: candidate.index,
                rect,
                footprint: candidate.footprint,
                blend: candidate.blend,
                content: mem::take(candidate.content),
                slot: (x, y),
            });
            x += rect.width;
            shelf = shelf.max(rect.height);
        }
        self.draw_layer_atlas_page(page);
    }

    fn draw_layer_atlas_page(&mut self, mut page: Vec<PlacedLayer>) {
        let used = |end: u32| {
            end.next_power_of_two()
                .clamp(LAYER_SIZE_STEP, LAYER_ATLAS_SIZE)
        };
        let width = used(
            page.iter()
                .map(|layer| layer.slot.0 + layer.rect.width)
                .max()
                .unwrap_or(0),
        );
        let height = used(
            page.iter()
                .map(|layer| layer.slot.1 + layer.rect.height)
                .max()
                .unwrap_or(0),
        );
        let mut commands = CommandList::new();
        for layer in &mut page {
            translate_commands(
                &mut layer.content,
                Twips::from_pixels_i32(layer.slot.0 as i32 - layer.rect.x as i32),
                Twips::from_pixels_i32(layer.slot.1 as i32 - layer.rect.y as i32),
            );
            commands.commands.append(&mut layer.content.commands);
        }
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            commands,
            self.uploads,
            self.chunk_buffers,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        target.ensure_cleared(self.draw_encoder);
        crate::backend::submit_if_too_many_passes(
            self.descriptors,
            self.uploads,
            self.draw_encoder.recorder,
        );
        let texture = Arc::new(target.take_color_texture());
        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.bitmap,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });
        for layer in page {
            self.atlas_layers[layer.index] = Some(AtlasLayer {
                texture: texture.clone(),
                binds: binds.clone(),
                size: (width, height),
                slot: layer.slot,
                rect: layer.rect,
                footprint: layer.footprint,
                blend: layer.blend,
            });
        }
    }

    /// Composites a layer from its page, as `blend` composites one from its own texture.
    fn composite_atlas_layer(&mut self, layer: AtlasLayer) {
        let AtlasLayer {
            texture,
            binds,
            size: (width, height),
            slot: (x, y),
            rect,
            footprint,
            blend,
        } = layer;
        let matrix = Matrix::translate(
            Twips::from_pixels_i32(rect.x as i32),
            Twips::from_pixels_i32(rect.y as i32),
        ) * Matrix::scale(rect.width as f32, rect.height as f32);
        let (u0, u1, v0, v1) = (
            x as f32 / width as f32,
            (x + rect.width) as f32 / width as f32,
            y as f32 / height as f32,
            (y + rect.height) as f32 / height as f32,
        );
        let vertices = [
            PosUvVertex::new(0.0, 0.0, u0, v0),
            PosUvVertex::new(1.0, 0.0, u1, v0),
            PosUvVertex::new(1.0, 1.0, u1, v1),
            PosUvVertex::new(0.0, 1.0, u0, v1),
        ];
        let reads_below = self.reads_below(blend);
        if let (true, Some(block)) = (reads_below, &mut self.masked) {
            block.items.push(MaskedItem::Copy(footprint));
            block.reads_below = true;
        }
        self.add_to_current(
            Transform {
                matrix,
                color_transform: ColorTransform::default(),
                ..Default::default()
            },
            |_, _| Footprint {
                region: footprint,
                reads_below,
            },
            PendingGeometry::Quad {
                vertices: DrawVertices::CustomPosUvQuad(vertices),
                material: DrawMaterial::Texture {
                    _texture: Some(DrawTexture::Layer { _texture: texture }),
                    stage3d: false,
                    binds,
                    blend,
                },
            },
        );
    }

    fn reads_below(&self, blend: DirectBlend) -> bool {
        matches!(blend, DirectBlend::Complex(_)) && self.descriptors.fetch_blend.is_none()
    }

    fn parent_copy_region(&self, command: &Command) -> Option<PixelRegion> {
        let bounds = draw_bounds(command)?;
        let mut region = PixelRegion::from(bounds);
        region.x_min = region.x_min.saturating_sub(1);
        region.y_min = region.y_min.saturating_sub(1);
        region.x_max += 1;
        region.y_max += 1;
        region.clamp(self.width, self.height);
        Some(region)
    }
}

fn direct_blend(commands: &CommandList, blend_mode: &RenderBlendMode) -> Option<DirectBlend> {
    let blend = DirectBlend::for_layer(blend_mode, true)?;
    match commands.commands.as_slice() {
        [Command::RenderShape { shape, .. }] if as_mesh(shape).flat => {}
        [Command::RenderBitmap { .. }] => {}
        _ => return None,
    }
    (!matches!(blend, DirectBlend::Complex(_)) || draw_bounds(&commands.commands[0]).is_some())
        .then_some(blend)
}

fn draw_bounds(command: &Command) -> Option<swf::Rectangle<Twips>> {
    let bounds = match command {
        Command::RenderShape { shape, transform } => {
            if transform.perspective_projection.is_some() {
                return None;
            }
            transform.matrix * as_mesh(shape).bounds
        }
        Command::RenderBitmap {
            transform,
            pixel_snapping,
            region,
            ..
        } => {
            if transform.perspective_projection.is_some() {
                return None;
            }
            let mut matrix = transform.matrix;
            pixel_snapping.apply(&mut matrix);
            matrix
                * swf::Rectangle {
                    x_min: Twips::ZERO,
                    y_min: Twips::ZERO,
                    x_max: Twips::from_pixels(region.width().into()),
                    y_max: Twips::from_pixels(region.height().into()),
                }
        }
        _ => return None,
    };
    Some(bounds)
}

pub(crate) fn fits_blended_slot(commands: &mut CommandList, width: u32, height: u32) -> bool {
    let right = Twips::from_pixels_i32(width as i32);
    let bottom = Twips::from_pixels_i32(height as i32);
    commands.commands.iter_mut().all(|command| {
        let draw = match command {
            Command::Blend(content, mode) => {
                if direct_blend(content, mode).is_none() {
                    return false;
                }
                &mut content.commands[0]
            }
            draw => draw,
        };
        if let Command::RenderBitmap {
            pixel_snapping,
            transform,
            ..
        } = draw
        {
            // Half-pixel ties can round differently after translation into the page.
            pixel_snapping.apply(&mut transform.matrix);
            *pixel_snapping = PixelSnapping::Never;
        }
        draw_bounds(draw).is_some_and(|bounds| {
            bounds.is_valid()
                && bounds.x_min >= Twips::ZERO
                && bounds.x_max <= right
                && bounds.y_min >= Twips::ZERO
                && bounds.y_max <= bottom
        })
    })
}

impl CommandHandler for WgpuCommandHandler<'_, '_> {
    fn blend(&mut self, mut commands: CommandList, blend_mode: RenderBlendMode) {
        crate::stats::count(
            &crate::stats::BLEND_LAYERS[match &blend_mode {
                RenderBlendMode::Builtin(mode) => *mode as usize,
                RenderBlendMode::Shader(_) => 15,
            }],
        );
        if let Some(Some(layer)) = self.atlas_layers.pop_front() {
            self.composite_atlas_layer(layer);
            return;
        }
        if self.try_blend_directly(&mut commands, &blend_mode) {
            return;
        }
        // Dual-source multiply blends each sample with its own pixels below, which changes a layer's
        // multisampled edges, so layers multiply through the parent copy like the other complex modes.
        let direct = DirectBlend::for_layer(&blend_mode, false);
        let footprint = commands_footprint(&commands, self.width, self.height);
        let layer_rect = self.layer_rect(&blend_mode, &commands, footprint);
        if let Some(rect) = layer_rect {
            translate_commands(
                &mut commands,
                -Twips::from_pixels_i32(rect.x as i32),
                -Twips::from_pixels_i32(rect.y as i32),
            );
        }
        let (surface_width, surface_height) =
            layer_rect.map_or((self.width, self.height), |rect| (rect.width, rect.height));
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            surface_width,
            surface_height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target_layer = if let RenderBlendMode::Builtin(BlendMode::Layer) = &blend_mode {
            LayerRef::Current
        } else {
            self.nearest_layer
        };
        let blend_type = BlendType::from(blend_mode);
        let clear_color = blend_type.default_color();
        let target = surface.draw_commands(
            RenderTargetMode::FreshWithColor(clear_color),
            self.descriptors,
            self.meshes,
            commands,
            self.uploads,
            self.chunk_buffers,
            self.draw_encoder,
            target_layer,
            self.texture_pool,
        );
        target.ensure_cleared(self.draw_encoder);
        crate::backend::submit_if_too_many_passes(
            self.descriptors,
            self.uploads,
            self.draw_encoder.recorder,
        );

        // We currently do not support shader blends in masks. In order not to
        // break other parts of the scene, we just fall back to a normal blend.
        //
        // TODO Add support for shader blends in masks.
        let is_shader_blend_in_mask =
            self.mask_state.count > 0 && matches!(blend_type, BlendType::Shader(_));
        let direct = if is_shader_blend_in_mask {
            Some(DirectBlend::NORMAL)
        } else {
            direct
        };

        match direct {
            Some(blend_mode) => {
                let origin = layer_rect.map_or(Matrix::IDENTITY, |rect| {
                    Matrix::translate(
                        Twips::from_pixels_i32(rect.x as i32),
                        Twips::from_pixels_i32(rect.y as i32),
                    )
                });
                let transform = Transform {
                    matrix: origin * Matrix::scale(target.width() as f32, target.height() as f32),
                    tz: 0.0,
                    color_transform: Default::default(),
                    perspective_projection: None,
                };
                let texture = target.take_color_texture();
                let bind_group =
                    self.descriptors
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            layout: &self.descriptors.bind_layouts.bitmap,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(texture.view()),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(
                                        self.descriptors.bitmap_samplers.get_sampler(false, false),
                                    ),
                                },
                            ],
                            label: None,
                        });
                let reads_below = self.reads_below(blend_mode);
                if reads_below && footprint.is_empty() {
                    return;
                }
                if let (true, Some(block)) = (reads_below, &mut self.masked) {
                    block.items.push(MaskedItem::Copy(footprint));
                    block.reads_below = true;
                }
                let footprint = Footprint {
                    region: footprint,
                    reads_below,
                };
                self.add_to_current(
                    transform,
                    |_, _| footprint,
                    PendingGeometry::Quad {
                        vertices: DrawVertices::PosUvQuad,
                        material: DrawMaterial::Texture {
                            _texture: Some(DrawTexture::Layer {
                                _texture: Arc::new(texture),
                            }),
                            stage3d: false,
                            binds: bind_group,
                            blend: blend_mode,
                        },
                    },
                );
            }
            None => {
                // Alpha and Erase change the nearest layer, and shaders may
                // change pixels the layer doesn't cover.
                let region = match blend_type {
                    BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
                    | BlendType::Shader(_) => None,
                    _ => Some(footprint),
                };
                let chunk_blend_mode = match blend_type {
                    BlendType::Complex(complex) => ChunkBlendMode::Complex(complex),
                    BlendType::Shader(shader) => ChunkBlendMode::Shader(shader),
                    _ => unreachable!(),
                };
                let chunk = Chunk::Blend {
                    texture: target.take_color_texture(),
                    blend_mode: chunk_blend_mode,
                    needs_stencil: self.mask_state.count > 0,
                    region: layer_rect,
                };
                if let Some(block) = &mut self.masked {
                    block.regions.push(
                        region.unwrap_or(PixelRegion::for_whole_size(self.width, self.height)),
                    );
                    block.reads_below = true;
                    block.items.push(MaskedItem::Blend(chunk));
                } else if let Some(region) = region {
                    self.add_to_batch(
                        self.width,
                        self.height,
                        &[region],
                        true,
                        None,
                        BatchItem::Blend(chunk),
                    );
                } else {
                    self.flush_batch();
                    self.flush_current();
                    self.lists.chunks.push(chunk);
                    self.needs_stencil = false;
                }
            }
        }
    }

    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    ) {
        self.add_bitmap(
            bitmap,
            transform,
            smoothing,
            pixel_snapping,
            region,
            DirectBlend::NORMAL,
        );
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, transform: Transform) {
        let mut matrix = transform.matrix;
        {
            let texture = as_texture(&bitmap);
            matrix *= Matrix::scale(
                texture.texture.width() as f32,
                texture.texture.height() as f32,
            );
        }

        let binds = as_texture(&bitmap)
            .bind_group(
                false,
                false,
                &self.descriptors.device,
                &self.descriptors.bind_layouts.bitmap,
                bitmap.clone(),
                &self.descriptors.bitmap_samplers,
            )
            .bind_group
            .clone();
        self.add_to_current(
            Transform {
                matrix,
                ..transform
            },
            Self::quad_footprint,
            PendingGeometry::Quad {
                vertices: DrawVertices::PosUvQuad,
                material: DrawMaterial::Texture {
                    binds,
                    _texture: Some(DrawTexture::Bitmap { _handle: bitmap }),
                    blend: DirectBlend::NORMAL,
                    stage3d: true,
                },
            },
        );
    }

    fn render_shape(&mut self, shape: ShapeHandle, transform: Transform) {
        self.add_shape(shape, transform, DirectBlend::NORMAL);
    }

    fn draw_rect(&mut self, color: Color, matrix: Matrix) {
        self.add_to_current(
            Transform {
                matrix,
                color_transform: ColorTransform::multiply_from(color),
                ..Default::default()
            },
            Self::quad_footprint,
            PendingGeometry::Quad {
                vertices: DrawVertices::PosColorQuad,
                material: DrawMaterial::Color(DirectBlend::NORMAL),
            },
        );
    }

    fn draw_line(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;

            self.add_to_current(
                Transform {
                    matrix,
                    color_transform: ColorTransform::multiply_from(color),
                    ..Default::default()
                },
                Self::quad_footprint,
                PendingGeometry::Quad {
                    vertices: DrawVertices::Line,
                    material: DrawMaterial::Line,
                },
            );
        }
    }

    fn draw_line_rect(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line_rect(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;

            self.add_to_current(
                Transform {
                    matrix,
                    color_transform: ColorTransform::multiply_from(color),
                    ..Default::default()
                },
                Self::quad_footprint,
                PendingGeometry::Quad {
                    vertices: DrawVertices::RectLine,
                    material: DrawMaterial::Line,
                },
            );
        }
    }

    fn push_mask(&mut self) {
        self.mask_state.push_mask();
        self.record_mask();
    }

    fn activate_mask(&mut self) {
        self.mask_state.activate_mask();
        self.record_mask();
    }

    fn deactivate_mask(&mut self) {
        self.mask_state.deactivate_mask();
        self.record_mask();
    }

    fn pop_mask(&mut self) {
        self.mask_state.pop_mask();
        self.record_mask();
        if self.mask_state.count == 0 {
            self.finish_masked_block();
        }
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            self.width,
            self.height,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let maskee = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            maskee_commands,
            self.uploads,
            self.chunk_buffers,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        maskee.ensure_cleared(self.draw_encoder);
        let matrix = Matrix::scale(maskee.width() as f32, maskee.height() as f32);
        let maskee = maskee.take_color_texture();

        let mask = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            mask_commands,
            self.uploads,
            self.chunk_buffers,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        mask.ensure_cleared(self.draw_encoder);
        let mask = mask.take_color_texture();

        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.alpha_mask,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(maskee.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });

        self.add_to_current(
            Transform {
                matrix,
                color_transform: Default::default(),
                ..Default::default()
            },
            Self::quad_footprint,
            PendingGeometry::Quad {
                vertices: DrawVertices::PosQuad,
                material: DrawMaterial::AlphaMask {
                    _textures: Arc::new([maskee, mask]),
                    binds,
                },
            },
        );
    }
}

const UNIT_SQUARE: swf::Rectangle<Twips> = swf::Rectangle {
    x_min: Twips::ZERO,
    y_min: Twips::ZERO,
    x_max: Twips::ONE_PX,
    y_max: Twips::ONE_PX,
};

fn footprint(
    matrix: &Matrix,
    bounds: swf::Rectangle<Twips>,
    width: u32,
    height: u32,
) -> PixelRegion {
    let mut region = PixelRegion::from(*matrix * bounds);
    region.x_min = region.x_min.saturating_sub(1);
    region.y_min = region.y_min.saturating_sub(1);
    region.x_max = region.x_max.saturating_add(1);
    region.y_max = region.y_max.saturating_add(1);
    region.clamp(width, height);
    region
}

/// Compositing a layer of `commands` changes only the pixels they land on:
/// layers start transparent, and blends leave what's below a transparent
/// pixel alone (except Alpha and Erase, which change the layer they're in).
pub(crate) fn commands_footprint(commands: &CommandList, width: u32, height: u32) -> PixelRegion {
    let quad = |matrix: &Matrix| footprint(matrix, UNIT_SQUARE, width, height);
    let mut union: Option<PixelRegion> = None;
    let mut add = |region: PixelRegion| {
        if !region.is_empty() {
            match &mut union {
                Some(union) => union.union(region),
                None => union = Some(region),
            }
        }
    };
    for command in &commands.commands {
        match command {
            Command::RenderShape { shape, transform } => add(footprint(
                &transform.matrix,
                as_mesh(shape).bounds,
                width,
                height,
            )),
            Command::RenderBitmap {
                transform,
                pixel_snapping,
                region,
                ..
            } => {
                let mut matrix = transform.matrix;
                pixel_snapping.apply(&mut matrix);
                matrix *= Matrix::scale(region.width() as f32, region.height() as f32);
                add(quad(&matrix))
            }
            Command::RenderStage3D { bitmap, transform } => {
                let texture = &as_texture(bitmap).texture;
                let matrix = transform.matrix
                    * Matrix::scale(texture.width() as f32, texture.height() as f32);
                add(quad(&matrix))
            }
            Command::DrawRect { matrix, .. } => add(quad(matrix)),
            Command::DrawLine { matrix, .. } | Command::DrawLineRect { matrix, .. } => {
                let mut matrix = *matrix;
                matrix.tx += Twips::HALF_PX;
                matrix.ty += Twips::HALF_PX;
                add(quad(&matrix))
            }
            Command::RenderAlphaMask {
                maskee_commands, ..
            } => add(commands_footprint(maskee_commands, width, height)),
            Command::Blend(commands, _) => add(commands_footprint(commands, width, height)),
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
    union.unwrap_or(PixelRegion::for_whole_size(0, 0))
}
