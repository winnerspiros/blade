//! A video decoder's frames read in place as Y'CbCr textures: Android hardware buffers,
//! and on Windows D3D11 textures shared by NT handle (see `d3d11.rs`).

use ash::vk;
#[cfg(target_os = "android")]
use std::ffi::c_void;

/// How a Y'CbCr sampler turns the stored codes into what the shader reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum YcbcrModel {
    /// The codes as stored: Cr, Y', Cb in red, green and blue, the chroma centred on zero.
    Identity,
    Bt601,
    Bt709,
    Bt2020,
}

/// The format of a kind of hardware buffer, as its imports and their sampler must share it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareBufferFormat {
    pub(super) format: vk::Format,
    pub(super) external: u64,
    pub(super) features: vk::FormatFeatureFlags,
}

/// A sampler with an immutable Y'CbCr conversion, for `ShaderBinding::YcbcrTexture`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YcbcrSampler {
    pub sampler: super::Sampler,
    pub(super) conversion: vk::SamplerYcbcrConversion,
    pub(super) format: HardwareBufferFormat,
}

/// A hardware buffer bound to Vulkan memory; it holds a reference to the buffer until destroyed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareBufferImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub view: super::TextureView,
}

impl super::Context {
    #[cfg(target_os = "android")]
    /// Whether hardware buffers can be imported and sampled with Y'CbCr conversion.
    pub fn imports_hardware_buffers(&self) -> bool {
        self.device.hardware_buffer.is_some()
    }

    #[cfg(target_os = "android")]
    fn hardware_buffer_properties(
        &self,
        buffer: *mut c_void,
    ) -> Option<(
        vk::AndroidHardwareBufferPropertiesANDROID<'static>,
        HardwareBufferFormat,
    )> {
        let ext = self.device.hardware_buffer.as_ref()?;
        let mut format = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut props =
            vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut format);
        unsafe { ext.get_android_hardware_buffer_properties(buffer.cast(), &mut props) }.ok()?;
        let props = vk::AndroidHardwareBufferPropertiesANDROID {
            allocation_size: props.allocation_size,
            memory_type_bits: props.memory_type_bits,
            ..Default::default()
        };
        let format = HardwareBufferFormat {
            format: format.format,
            external: if format.format == vk::Format::UNDEFINED {
                format.external_format
            } else {
                0
            },
            features: format.format_features,
        };
        Some((props, format))
    }

    /// The format of a live `AHardwareBuffer`, or none when it cannot be imported.
    ///
    /// # Safety
    /// `buffer` must be a valid `AHardwareBuffer` pointer.
    #[cfg(target_os = "android")]
    pub unsafe fn hardware_buffer_format(
        &self,
        buffer: *mut c_void,
    ) -> Option<HardwareBufferFormat> {
        self.hardware_buffer_properties(buffer).map(|(_, f)| f)
    }

    /// A sampler that reads images of `format` through `model`, studio range when `narrow`.
    /// Its chroma is taken from the nearest cosited sample where the format allows.
    pub fn create_ycbcr_sampler(
        &self,
        format: HardwareBufferFormat,
        model: YcbcrModel,
        narrow: bool,
    ) -> YcbcrSampler {
        let cosited = format
            .features
            .contains(vk::FormatFeatureFlags::COSITED_CHROMA_SAMPLES);
        let offset = if cosited {
            vk::ChromaLocation::COSITED_EVEN
        } else {
            vk::ChromaLocation::MIDPOINT
        };
        let info = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(format.format)
            .ycbcr_model(match model {
                YcbcrModel::Identity => vk::SamplerYcbcrModelConversion::YCBCR_IDENTITY,
                YcbcrModel::Bt601 => vk::SamplerYcbcrModelConversion::YCBCR_601,
                YcbcrModel::Bt709 => vk::SamplerYcbcrModelConversion::YCBCR_709,
                YcbcrModel::Bt2020 => vk::SamplerYcbcrModelConversion::YCBCR_2020,
            })
            .ycbcr_range(if narrow {
                vk::SamplerYcbcrRange::ITU_NARROW
            } else {
                vk::SamplerYcbcrRange::ITU_FULL
            })
            .x_chroma_offset(offset)
            .y_chroma_offset(offset)
            .chroma_filter(vk::Filter::NEAREST);
        #[cfg(target_os = "android")]
        let mut external = vk::ExternalFormatANDROID::default().external_format(format.external);
        #[cfg(target_os = "android")]
        let info = info.push_next(&mut external);
        let core = &self.device.core;
        let conversion = unsafe { core.create_sampler_ycbcr_conversion(&info, None) }.unwrap();
        let mut with = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .push_next(&mut with);
        let raw = unsafe { core.create_sampler(&sampler_info, None) }.unwrap();
        YcbcrSampler {
            sampler: super::Sampler { raw },
            conversion,
            format,
        }
    }

    pub fn destroy_ycbcr_sampler(&self, sampler: YcbcrSampler) {
        unsafe {
            self.device.core.destroy_sampler(sampler.sampler.raw, None);
            self.device
                .core
                .destroy_sampler_ycbcr_conversion(sampler.conversion, None);
        }
    }

    /// Imports `buffer`, `width` by `height` as it describes itself, to be read through
    /// `sampler`; none when its format is not the sampler's or the import fails.
    ///
    /// # Safety
    /// `buffer` must be a valid `AHardwareBuffer` pointer; the import takes its own reference.
    #[cfg(target_os = "android")]
    pub unsafe fn import_hardware_buffer(
        &self,
        buffer: *mut c_void,
        (width, height): (u32, u32),
        sampler: &YcbcrSampler,
    ) -> Option<HardwareBufferImage> {
        let (props, format) = self.hardware_buffer_properties(buffer)?;
        if format != sampler.format || props.memory_type_bits == 0 {
            return None;
        }
        let core = &self.device.core;
        let mut external_memory = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let mut external_format =
            vk::ExternalFormatANDROID::default().external_format(format.external);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format.format)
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
            .push_next(&mut external_memory)
            .push_next(&mut external_format);
        let image = unsafe { core.create_image(&image_info, None) }.ok()?;
        let mut import =
            vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(buffer.cast());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(props.allocation_size)
            .memory_type_index(props.memory_type_bits.trailing_zeros())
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
            .format(format.format)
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

    /// Lets go of an import and its reference to the buffer, once no command reads it.
    pub fn destroy_hardware_buffer_image(&self, image: HardwareBufferImage) {
        unsafe {
            self.device.core.destroy_image_view(image.view.raw, None);
            self.device.core.destroy_image(image.image, None);
            self.device.core.free_memory(image.memory, None);
        }
    }
}

impl super::CommandEncoder {
    /// Takes an import from its producer, as it last wrote it, for fragment shaders to read.
    /// The producer must have finished writing (its fence waited) before submission.
    pub fn acquire_hardware_buffer(&mut self, image: &HardwareBufferImage) {
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(if cfg!(target_os = "android") {
                vk::QUEUE_FAMILY_FOREIGN_EXT
            } else {
                vk::QUEUE_FAMILY_EXTERNAL
            })
            .dst_queue_family_index(self.queue_family_index)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .image(image.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                level_count: 1,
                layer_count: 1,
                ..Default::default()
            });
        unsafe {
            self.device.core.cmd_pipeline_barrier(
                self.buffers[0].raw,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }
}
