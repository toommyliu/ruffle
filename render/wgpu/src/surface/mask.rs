use enum_map::Enum;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Enum)]
pub enum MaskMode {
    NoMask,
    DrawMaskStencil,
    DrawMaskedContent,
    ClearMaskStencil,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskState {
    pub mode: MaskMode,
    pub count: u32,
}

impl MaskState {
    pub fn empty() -> Self {
        MaskState {
            mode: MaskMode::NoMask,
            count: 0,
        }
    }
}

impl MaskState {
    pub fn stencil_reference(self) -> Option<u32> {
        match self.mode {
            MaskMode::NoMask => None,
            MaskMode::DrawMaskStencil => Some(self.count - 1),
            MaskMode::DrawMaskedContent | MaskMode::ClearMaskStencil => Some(self.count),
        }
    }
}
