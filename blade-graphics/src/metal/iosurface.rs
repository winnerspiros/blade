//! IOSurfaces (a VideoToolbox decoder's frames) read in place: each plane as its own texture.

use objc2::encode::{Encoding, RefEncode};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{self as metal};
use std::ffi::c_void;

/// An `IOSurfaceRef`'s pointee, named so Objective-C's type checks see the right encoding.
#[repr(C)]
struct IoSurface {
    _private: [u8; 0],
}

unsafe impl RefEncode for IoSurface {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("__IOSurface", &[]));
}

impl super::Context {
    /// Plane `plane` of `surface`, `width` by `height` texels of `format`, as a texture
    /// read in place; none when Metal refuses it. Destroy it with `destroy_texture`.
    ///
    /// # Safety
    /// `surface` must be a live `IOSurfaceRef`; the texture keeps its own reference.
    pub unsafe fn import_iosurface_plane(
        &self,
        surface: *mut c_void,
        plane: usize,
        format: crate::TextureFormat,
        (width, height): (u32, u32),
    ) -> Option<super::Texture> {
        if surface.is_null() {
            return None;
        }
        let object: Option<Retained<ProtocolObject<dyn metal::MTLTexture>>> =
            objc2::rc::autoreleasepool(|_| unsafe {
                let descriptor = metal::MTLTextureDescriptor::new();
                descriptor.setTextureType(metal::MTLTextureType::Type2D);
                descriptor.setWidth(width as usize);
                descriptor.setHeight(height as usize);
                descriptor.setPixelFormat(super::map_texture_format(format));
                descriptor.setUsage(metal::MTLTextureUsage::ShaderRead);
                descriptor.setStorageMode(metal::MTLStorageMode::Shared);
                let device = self.device.lock().unwrap();
                let surface = surface.cast::<IoSurface>();
                msg_send![&**device, newTextureWithDescriptor: &*descriptor, iosurface: surface, plane: plane]
            });
        object.map(|o| super::Texture {
            raw: Retained::into_raw(o),
        })
    }
}
