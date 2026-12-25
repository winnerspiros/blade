//! D3D11 textures (a Windows video decoder's NV12 or P010 frames) shared by NT handle and
//! imported as Y'CbCr images, sampled through the same converting samplers as on Android.

use ash::vk;

use super::{HardwareBufferFormat, HardwareBufferImage, YcbcrSampler};

const HANDLE_TYPE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE;

impl super::Context {
    /// The adapter's LUID, which a D3D11 device must be made on for its textures to import here.
    pub fn adapter_luid(&self) -> Option<[u8; 8]> {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe {
            self.inner
                .instance
                .get_physical_device_properties2
                .get_physical_device_properties2(self.physical_device, &mut props)
        };
        (id.device_luid_valid == vk::TRUE).then_some(id.device_luid)
    }

    /// The format D3D11 textures of NV12 (or P010 when `deep`) import as, when they can be
    /// imported and sampled with Y'CbCr conversion on this device.
    pub fn d3d11_texture_format(&self, deep: bool) -> Option<HardwareBufferFormat> {
        if !self.device.hardware_buffer {
            return None;
        }
        self.device.external_memory.as_ref()?;
        let format = if deep {
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        } else {
            vk::Format::G8_B8R8_2PLANE_420_UNORM
        };
        let instance = &self.inner.instance;
        let props = unsafe {
            instance
                .core
                .get_physical_device_format_properties(self.physical_device, format)
        };
        let features = props.optimal_tiling_features;
        let needed =
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::MIDPOINT_CHROMA_SAMPLES;
        if !features.contains(needed) {
            return None;
        }
        let mut external_info =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(HANDLE_TYPE);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .push_next(&mut external_info);
        let mut external = vk::ExternalImageFormatProperties::default();
        let mut out = vk::ImageFormatProperties2::default().push_next(&mut external);
        unsafe {
            instance
                .get_physical_device_properties2
                .get_physical_device_image_format_properties2(self.physical_device, &info, &mut out)
        }
        .ok()?;
        let importable = external
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE);
        importable.then_some(HardwareBufferFormat {
            format,
            external: 0,
            features,
        })
    }

    /// Imports the D3D11 texture shared as `handle`, `width` by `height`, to be read through
    /// `sampler`; none when the import fails. The handle stays the caller's to close.
    ///
    /// # Safety
    /// `handle` must be an NT handle to a live D3D11 texture of the sampler's format, made on
    /// the adapter of [`Self::adapter_luid`].
    pub unsafe fn import_d3d11_texture(
        &self,
        handle: isize,
        (width, height): (u32, u32),
        sampler: &YcbcrSampler,
    ) -> Option<HardwareBufferImage> {
        let ext = self.device.external_memory.as_ref()?;
        let core = &self.device.core;
        let format = sampler.format.format;
        let mut handle_props = vk::MemoryWin32HandlePropertiesKHR::default();
        unsafe { ext.get_memory_win32_handle_properties(HANDLE_TYPE, handle, &mut handle_props) }
            .ok()?;
        let mut external_memory =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE_TYPE);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_memory);
        let image = unsafe { core.create_image(&image_info, None) }.ok()?;
        let needs = unsafe { core.get_image_memory_requirements(image) };
        let types = needs.memory_type_bits & handle_props.memory_type_bits;
        if types == 0 {
            unsafe { core.destroy_image(image, None) };
            return None;
        }
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(HANDLE_TYPE)
            .handle(handle);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(types.trailing_zeros())
            .push_next(&mut import)
            .push_next(&mut dedicated);
        let Ok(memory) = (unsafe { core.allocate_memory(&alloc_info, None) }) else {
            unsafe { core.destroy_image(image, None) };
            return None;
        };
        let mut with = vk::SamplerYcbcrConversionInfo::default().conversion(sampler.conversion);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                level_count: 1,
                layer_count: 1,
                ..Default::default()
            })
            .push_next(&mut with);
        let raw = unsafe {
            core.bind_image_memory(image, memory, 0)
                .and_then(|()| core.create_image_view(&view_info, None))
        };
        let Ok(raw) = raw else {
            unsafe {
                core.destroy_image(image, None);
                core.free_memory(memory, None);
            }
            return None;
        };
        Some(HardwareBufferImage {
            image,
            memory,
            view: super::TextureView {
                raw,
                target_size: [width as u16, height as u16],
                aspects: crate::TexelAspects::COLOR,
                attachment_resident: false,
            },
        })
    }
}
