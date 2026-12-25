use ash::vk::{self, Handle as _};
use std::{
    collections::VecDeque,
    mem,
    sync::{Arc, atomic},
};

impl super::Surface {
    pub fn info(&self) -> crate::SurfaceInfo {
        crate::SurfaceInfo {
            format: self.swapchain.format,
            alpha: self.swapchain.alpha,
            usage: self.swapchain.usage,
            transform: self.swapchain.transform,
        }
    }

    unsafe fn deinit_swapchain(&mut self, raw_device: &ash::Device) {
        unsafe {
            let _ = raw_device.device_wait_idle();
            self.device
                .destroy_swapchain(mem::take(&mut self.swapchain.raw), None);
        }
        for frame in self.frames.drain(..) {
            for view in frame.xr_views {
                if view != vk::ImageView::null() {
                    unsafe { raw_device.destroy_image_view(view, None) };
                }
            }
            unsafe {
                raw_device.destroy_image_view(frame.view, None);
                raw_device.destroy_semaphore(frame.acquire_semaphore, None);
                raw_device.destroy_semaphore(frame.present_semaphore, None);
            }
        }
    }

    fn empty_frame(&self) -> super::Frame {
        super::Frame {
            internal: self.frames.first().copied().unwrap_or_default(),
            swapchain: self.swapchain,
            image_index: None,
            present_id: 0,
            #[cfg(feature = "xr")]
            xr_swapchain: 0,
            xr_view_count: 0,
            xr_views: [crate::xr::View::default(); super::MAX_XR_VIEWS],
        }
    }

    pub fn acquire_frame(&mut self) -> super::Frame {
        match self.try_acquire_frame(!0) {
            Ok(acquired) => acquired.frame,
            Err(error) => {
                log::warn!("Acquire failed: {error}");
                self.empty_frame()
            }
        }
    }

    /// Acquire the next image, waiting at most `timeout_ns` for it.
    pub fn try_acquire_frame(
        &mut self,
        timeout_ns: u64,
    ) -> Result<crate::Acquired, crate::SurfaceError> {
        if self.swapchain.raw == vk::SwapchainKHR::null() {
            return Err(crate::SurfaceError::OutOfDate);
        }
        self.wait_for_latency(timeout_ns);
        let acquire_semaphore = self.next_semaphore;
        let (index, suboptimal) = unsafe {
            self.device.acquire_next_image(
                self.swapchain.raw,
                timeout_ns,
                acquire_semaphore,
                vk::Fence::null(),
            )
        }
        .map_err(map_surface_error)?;
        self.next_semaphore = mem::replace(
            &mut self.frames[index as usize].acquire_semaphore,
            acquire_semaphore,
        );
        let mut frame = self.empty_frame();
        frame.internal = self.frames[index as usize];
        frame.image_index = Some(index);
        if self.present_wait.is_some() {
            frame.present_id = self.next_present_id;
            self.next_present_id += 1;
        }
        Ok(crate::Acquired { frame, suboptimal })
    }

    /// Hold back until at most `max_frame_latency` presents are not yet on
    /// screen (or drawn). A wait cut short by the timeout or a lost window goes on anyway.
    fn wait_for_latency(&mut self, timeout_ns: u64) {
        if let Some(ref mut pacing) = self.submit_pacing {
            pacing.wait(self.max_frame_latency as usize, timeout_ns);
        }
        let Some(ref present_wait) = self.present_wait else {
            return;
        };
        let Some(present_id) = self
            .next_present_id
            .checked_sub(self.max_frame_latency.into())
        else {
            return;
        };
        if present_id < self.first_present_id {
            return;
        }
        let timeout_ns = timeout_ns.min(PRESENT_WAIT_NS);
        match unsafe { present_wait.wait_for_present(self.swapchain.raw, present_id, timeout_ns) } {
            Ok(()) | Err(vk::Result::TIMEOUT) => {}
            Err(error) => log::warn!("Present wait failed: {error}"),
        }
    }
}

impl super::SubmitPacing {
    /// Wait for the GPU to finish what was submitted before the acquire
    /// `latency - 1` acquires ago, so at most `latency` frames are in flight.
    fn wait(&mut self, latency: usize, timeout_ns: u64) {
        let progress = self.last_progress.load(atomic::Ordering::Relaxed);
        self.acquired.push_back(progress);
        if self.acquired.len() < latency {
            return;
        }
        let values = [self.acquired.pop_front().unwrap_or(progress)];
        let semaphores = [self.timeline_semaphore];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let timeout_ns = timeout_ns.min(PRESENT_WAIT_NS);
        match unsafe { self.device.wait_semaphores(&wait_info, timeout_ns) } {
            Ok(()) | Err(vk::Result::TIMEOUT) => {}
            Err(error) => log::warn!("Submission wait failed: {error}"),
        }
    }
}

/// Longest a present wait holds an acquire, so a frame never shown can't stall it.
const PRESENT_WAIT_NS: u64 = 100_000_000;

/// The display's turn when it is one drawing can take on, else none.
fn map_transform(
    current: vk::SurfaceTransformFlagsKHR,
) -> (crate::SurfaceTransform, vk::SurfaceTransformFlagsKHR) {
    use crate::SurfaceTransform as St;
    use vk::SurfaceTransformFlagsKHR as Vk;
    match current {
        Vk::ROTATE_90 => (St::Rotate90, current),
        Vk::ROTATE_180 => (St::Rotate180, current),
        Vk::ROTATE_270 => (St::Rotate270, current),
        _ => (St::Identity, Vk::IDENTITY),
    }
}

fn map_surface_error(result: vk::Result) -> crate::SurfaceError {
    match result {
        vk::Result::TIMEOUT | vk::Result::NOT_READY => crate::SurfaceError::Timeout,
        vk::Result::ERROR_OUT_OF_DATE_KHR => crate::SurfaceError::OutOfDate,
        vk::Result::ERROR_SURFACE_LOST_KHR | vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => {
            crate::SurfaceError::Lost
        }
        other => {
            log::error!("Surface error: {other}");
            crate::SurfaceError::Other
        }
    }
}

impl super::Context {
    pub fn create_surface<
        I: raw_window_handle::HasWindowHandle + raw_window_handle::HasDisplayHandle,
    >(
        &self,
        window: &I,
    ) -> Result<super::Surface, crate::NotSupportedError> {
        let khr_swapchain = self
            .device
            .swapchain
            .clone()
            .ok_or(crate::NotSupportedError::NoSupportedDeviceFound)?;
        let raw = self.create_raw_surface(window)?;

        let mut surface_info = vk::PhysicalDeviceSurfaceInfo2KHR {
            surface: raw,
            ..Default::default()
        };
        let mut fullscreen_exclusive_win32 = vk::SurfaceFullScreenExclusiveWin32InfoEXT::default();
        surface_info = surface_info.push_next(&mut fullscreen_exclusive_win32);
        let mut fullscreen_exclusive_ext = vk::SurfaceCapabilitiesFullScreenExclusiveEXT::default();
        let mut capabilities2_khr =
            vk::SurfaceCapabilities2KHR::default().push_next(&mut fullscreen_exclusive_ext);
        let _ = unsafe {
            self.inner
                .instance
                .get_surface_capabilities2
                .as_ref()
                .unwrap()
                .get_physical_device_surface_capabilities2(
                    self.physical_device,
                    &surface_info,
                    &mut capabilities2_khr,
                )
        };
        log::debug!("{:?}", capabilities2_khr.surface_capabilities);

        let semaphore_create_info = vk::SemaphoreCreateInfo::default();
        let next_semaphore = unsafe {
            self.device
                .core
                .create_semaphore(&semaphore_create_info, None)
                .unwrap()
        };

        Ok(super::Surface {
            device: khr_swapchain,
            raw,
            frames: Vec::new(),
            next_semaphore,
            swapchain: super::Swapchain {
                raw: vk::SwapchainKHR::null(),
                format: crate::TextureFormat::Rgba8Unorm,
                alpha: crate::AlphaMode::Ignored,
                usage: crate::TextureUsage::empty(),
                target_size: [0; 2],
                attachment_resident: false,
                transform: crate::SurfaceTransform::Identity,
            },
            full_screen_exclusive: fullscreen_exclusive_ext.full_screen_exclusive_supported != 0,
            present_wait: None,
            max_frame_latency: 0,
            next_present_id: 1,
            first_present_id: 1,
            submit_pacing: None,
        })
    }

    fn create_raw_surface<
        I: raw_window_handle::HasWindowHandle + raw_window_handle::HasDisplayHandle,
    >(
        &self,
        window: &I,
    ) -> Result<vk::SurfaceKHR, crate::NotSupportedError> {
        let khr_surface = self
            .inner
            .instance
            .surface
            .as_ref()
            .ok_or(crate::NotSupportedError::PlatformNotSupported)?;
        let display = window
            .display_handle()
            .map_err(|_| crate::NotSupportedError::PlatformNotSupported)?;
        let handle = window
            .window_handle()
            .map_err(|_| crate::NotSupportedError::PlatformNotSupported)?;
        let raw = unsafe {
            ash_window::create_surface(
                &self.inner.entry,
                &self.inner.instance.core,
                display.as_raw(),
                handle.as_raw(),
                None,
            )
            .map_err(crate::PlatformError::init)?
        };
        if unsafe {
            khr_surface.get_physical_device_surface_support(
                self.physical_device,
                self.queue_family_index,
                raw,
            ) != Ok(true)
        } {
            log::warn!("Rejected for not presenting to the window surface");
            unsafe { khr_surface.destroy_surface(raw, None) };
            return Err(crate::NotSupportedError::PlatformNotSupported);
        }
        Ok(raw)
    }

    /// Move a surface to a new window, as Android hands out a new native
    /// window on resume. The swapchain is gone until the next reconfigure.
    pub fn recreate_surface<
        I: raw_window_handle::HasWindowHandle + raw_window_handle::HasDisplayHandle,
    >(
        &self,
        surface: &mut super::Surface,
        window: &I,
    ) -> Result<(), crate::NotSupportedError> {
        unsafe { surface.deinit_swapchain(&self.device.core) };
        if let Some(ref khr_surface) = self.inner.instance.surface {
            unsafe { khr_surface.destroy_surface(mem::take(&mut surface.raw), None) };
        }
        surface.raw = self.create_raw_surface(window)?;
        surface.swapchain.target_size = [0; 2];
        Ok(())
    }

    pub fn destroy_surface(&self, surface: &mut super::Surface) {
        unsafe {
            surface.deinit_swapchain(&self.device.core);
            self.device
                .core
                .destroy_semaphore(surface.next_semaphore, None)
        };
        if let Some(ref surface_instance) = self.inner.instance.surface {
            unsafe { surface_instance.destroy_surface(surface.raw, None) };
        }
    }

    pub fn reconfigure_surface(&self, surface: &mut super::Surface, config: crate::SurfaceConfig) {
        if let Err(error) = self.try_reconfigure_surface(surface, config) {
            log::error!("Surface reconfiguration failed: {error}");
        }
    }

    /// Rebuild the swapchain. On failure the old one is gone, and acquiring
    /// reports `OutOfDate` until a reconfiguration succeeds.
    pub fn try_reconfigure_surface(
        &self,
        surface: &mut super::Surface,
        config: crate::SurfaceConfig,
    ) -> Result<(), crate::SurfaceError> {
        let khr_surface = self
            .inner
            .instance
            .surface
            .as_ref()
            .ok_or(crate::SurfaceError::Other)?;
        let fail = |surface: &mut super::Surface,
                    error: crate::SurfaceError|
         -> Result<(), crate::SurfaceError> {
            unsafe { surface.deinit_swapchain(&self.device.core) };
            Err(error)
        };
        if config.size.width == 0 || config.size.height == 0 {
            return fail(surface, crate::SurfaceError::OutOfDate);
        }

        let capabilities = match unsafe {
            khr_surface.get_physical_device_surface_capabilities(self.physical_device, surface.raw)
        } {
            Ok(capabilities) => capabilities,
            Err(error) => return fail(surface, map_surface_error(error)),
        };
        let (transform, pre_transform) = if config.pre_rotate {
            map_transform(capabilities.current_transform)
        } else {
            (
                crate::SurfaceTransform::Identity,
                vk::SurfaceTransformFlagsKHR::IDENTITY,
            )
        };
        // Extents are in the display's native orientation.
        let size = if transform.swaps_axes() {
            vk::Extent2D {
                width: config.size.height,
                height: config.size.width,
            }
        } else {
            vk::Extent2D {
                width: config.size.width,
                height: config.size.height,
            }
        };
        if size.width < capabilities.min_image_extent.width
            || size.width > capabilities.max_image_extent.width
            || size.height < capabilities.min_image_extent.height
            || size.height > capabilities.max_image_extent.height
        {
            log::warn!(
                "Requested size {}x{} is outside of surface capabilities",
                size.width,
                size.height
            );
        }

        let (alpha, composite_alpha) = if config.transparent {
            if capabilities
                .supported_composite_alpha
                .contains(vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED)
            {
                (
                    crate::AlphaMode::PostMultiplied,
                    vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
                )
            } else if capabilities
                .supported_composite_alpha
                .contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED)
            {
                (
                    crate::AlphaMode::PreMultiplied,
                    vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                )
            } else {
                log::error!(
                    "No composite alpha flag for transparency: {:?}",
                    capabilities.supported_composite_alpha
                );
                (
                    crate::AlphaMode::Ignored,
                    vk::CompositeAlphaFlagsKHR::OPAQUE,
                )
            }
        } else {
            (
                crate::AlphaMode::Ignored,
                vk::CompositeAlphaFlagsKHR::OPAQUE,
            )
        };

        let (requested_frame_count, mode_preferences) = match config.display_sync {
            crate::DisplaySync::Block => (3, [vk::PresentModeKHR::FIFO].as_slice()),
            crate::DisplaySync::Recent => (
                3,
                [
                    vk::PresentModeKHR::MAILBOX,
                    vk::PresentModeKHR::FIFO_RELAXED,
                    vk::PresentModeKHR::IMMEDIATE,
                ]
                .as_slice(),
            ),
            crate::DisplaySync::Latest => (
                3,
                [super::init::FIFO_LATEST_READY, vk::PresentModeKHR::FIFO].as_slice(),
            ),
            // Android offers no IMMEDIATE: MAILBOX is as quick there, as the compositor
            // takes the newest frame at each refresh.
            crate::DisplaySync::Tear => (
                2,
                [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX].as_slice(),
            ),
        };
        let paced = config.max_frame_latency != 0;
        let requested_frame_count = match config.frame_count {
            0 => requested_frame_count,
            count => count,
        };
        let mut effective_frame_count = requested_frame_count.max(capabilities.min_image_count);
        if capabilities.max_image_count != 0 {
            effective_frame_count = effective_frame_count.min(capabilities.max_image_count);
        }

        let present_modes = match unsafe {
            khr_surface.get_physical_device_surface_present_modes(self.physical_device, surface.raw)
        } {
            Ok(mut modes) => {
                // Listed by the surface only once its extension is enabled.
                if !self.device.fifo_latest_ready {
                    modes.retain(|&m| m != super::init::FIFO_LATEST_READY);
                }
                modes
            }
            Err(error) => return fail(surface, map_surface_error(error)),
        };
        // FIFO is the one mode every driver has to offer.
        let present_mode = mode_preferences
            .iter()
            .copied()
            .find(|mode| present_modes.contains(mode))
            .unwrap_or(vk::PresentModeKHR::FIFO);
        log::info!(
            "Present mode {present_mode:?} for {:?}, of {present_modes:?}",
            config.display_sync
        );

        let queue_families = [self.queue_family_index];

        let mut supported_formats = Vec::new();
        let (format, surface_format) = if surface.swapchain.target_size[0] > 0 {
            let format = surface.swapchain.format;
            log::info!("Retaining current format: {:?}", format);
            let vk_color_space = match (format, config.color_space) {
                (
                    crate::TextureFormat::Bgra8Unorm | crate::TextureFormat::Rgba8Unorm,
                    crate::ColorSpace::Srgb,
                ) => vk::ColorSpaceKHR::SRGB_NONLINEAR,
                (crate::TextureFormat::Bgra8Unorm, crate::ColorSpace::Linear) => {
                    vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
                }
                (
                    crate::TextureFormat::Bgra8UnormSrgb | crate::TextureFormat::Rgba8UnormSrgb,
                    crate::ColorSpace::Linear,
                ) => vk::ColorSpaceKHR::default(),
                _ => panic!(
                    "Unexpected format {:?} under color space {:?}",
                    format, config.color_space
                ),
            };
            (
                format,
                vk::SurfaceFormatKHR {
                    format: super::map_texture_format(format),
                    color_space: vk_color_space,
                },
            )
        } else {
            supported_formats = match unsafe {
                khr_surface.get_physical_device_surface_formats(self.physical_device, surface.raw)
            } {
                Ok(formats) => formats,
                Err(error) => return fail(surface, map_surface_error(error)),
            };
            match config.color_space {
                crate::ColorSpace::Linear => {
                    let surface_format = vk::SurfaceFormatKHR {
                        format: vk::Format::B8G8R8A8_UNORM,
                        color_space: vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
                    };
                    let bgra = vk::SurfaceFormatKHR {
                        format: vk::Format::B8G8R8A8_SRGB,
                        color_space: vk::ColorSpaceKHR::default(),
                    };
                    let rgba = vk::SurfaceFormatKHR {
                        format: vk::Format::R8G8B8A8_SRGB,
                        color_space: vk::ColorSpaceKHR::default(),
                    };
                    if supported_formats.contains(&surface_format) {
                        log::info!("Using linear SRGB color space");
                        (crate::TextureFormat::Bgra8Unorm, surface_format)
                    } else if !supported_formats.contains(&bgra)
                        && supported_formats.contains(&rgba)
                    {
                        // Android's surfaces are RGBA: most offer no BGRA format.
                        (crate::TextureFormat::Rgba8UnormSrgb, rgba)
                    } else {
                        (crate::TextureFormat::Bgra8UnormSrgb, bgra)
                    }
                }
                crate::ColorSpace::Srgb => {
                    let bgra = vk::SurfaceFormatKHR {
                        format: vk::Format::B8G8R8A8_UNORM,
                        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                    };
                    let rgba = vk::SurfaceFormatKHR {
                        format: vk::Format::R8G8B8A8_UNORM,
                        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                    };
                    // Android's surfaces are RGBA: most offer no BGRA format.
                    if !supported_formats.contains(&bgra) && supported_formats.contains(&rgba) {
                        (crate::TextureFormat::Rgba8Unorm, rgba)
                    } else {
                        (crate::TextureFormat::Bgra8Unorm, bgra)
                    }
                }
            }
        };
        if !supported_formats.is_empty() && !supported_formats.contains(&surface_format) {
            log::error!("Surface formats are incompatible: {:?}", supported_formats);
        }

        // A usage the surface lacks is left out, so asking for one it may lack is safe.
        let map = |u| super::resource::map_texture_usage(u, crate::TexelAspects::COLOR);
        let usage = config
            .usage
            .iter()
            .filter(|&u| capabilities.supported_usage_flags.contains(map(u)))
            .collect::<crate::TextureUsage>();
        if usage != config.usage {
            log::warn!(
                "Surface usages {:?} are not all supported: {:?}",
                config.usage,
                capabilities.supported_usage_flags
            );
        }
        let vk_usage = map(usage);

        let mut full_screen_exclusive_info = vk::SurfaceFullScreenExclusiveInfoEXT {
            full_screen_exclusive: if config.allow_exclusive_full_screen {
                vk::FullScreenExclusiveEXT::ALLOWED
            } else {
                vk::FullScreenExclusiveEXT::DISALLOWED
            },
            ..Default::default()
        };

        let mut create_info = vk::SwapchainCreateInfoKHR {
            surface: surface.raw,
            min_image_count: effective_frame_count,
            image_format: surface_format.format,
            image_color_space: surface_format.color_space,
            image_extent: size,
            image_array_layers: 1,
            image_usage: vk_usage,
            pre_transform,
            composite_alpha,
            present_mode,
            old_swapchain: surface.swapchain.raw,
            ..Default::default()
        }
        .queue_family_indices(&queue_families);

        if surface.full_screen_exclusive {
            assert!(self.device.full_screen_exclusive.is_some());
            create_info = create_info.push_next(&mut full_screen_exclusive_info);
            log::info!(
                "Configuring exclusive full screen: {}",
                config.allow_exclusive_full_screen
            );
        }
        // `vkCreateSwapchainKHR` may succeed with a suboptimal swapchain: it
        // can still present, but no longer matches the surface exactly, so the
        // driver scales the result until the surface is reconfigured. `ash`
        // turns every non-`VK_SUCCESS` result into `Err` and drops the handle,
        // so call the entry point directly and keep it.
        let mut raw_swapchain = vk::SwapchainKHR::null();
        let create_result = unsafe {
            (surface.device.fp().create_swapchain_khr)(
                surface.device.device(),
                &create_info,
                std::ptr::null(),
                &mut raw_swapchain,
            )
        };
        match create_result {
            vk::Result::SUCCESS => {}
            vk::Result::SUBOPTIMAL_KHR => {
                log::warn!(
                    "Swapchain is suboptimal at {}x{}",
                    config.size.width,
                    config.size.height
                );
            }
            error => return fail(surface, map_surface_error(error)),
        }
        if raw_swapchain.is_null() {
            return fail(surface, crate::SurfaceError::Other);
        }

        unsafe {
            surface.deinit_swapchain(&self.device.core);
        }

        let images = match unsafe { surface.device.get_swapchain_images(raw_swapchain) } {
            Ok(images) => images,
            Err(error) => {
                unsafe { surface.device.destroy_swapchain(raw_swapchain, None) };
                return Err(map_surface_error(error));
            }
        };
        let target_size = [size.width as u16, size.height as u16];
        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        for image in images {
            let view_create_info = vk::ImageViewCreateInfo {
                image,
                view_type: vk::ImageViewType::TYPE_2D,
                format: surface_format.format,
                subresource_range,
                ..Default::default()
            };
            let view = unsafe {
                self.device
                    .core
                    .create_image_view(&view_create_info, None)
                    .unwrap()
            };
            let semaphore_create_info = vk::SemaphoreCreateInfo::default();
            let acquire_semaphore = unsafe {
                self.device
                    .core
                    .create_semaphore(&semaphore_create_info, None)
                    .unwrap()
            };
            let present_semaphore = unsafe {
                self.device
                    .core
                    .create_semaphore(&semaphore_create_info, None)
                    .unwrap()
            };
            surface.frames.push(super::InternalFrame {
                acquire_semaphore,
                present_semaphore,
                image,
                view,
                xr_views: [vk::ImageView::null(); super::MAX_XR_VIEWS],
            });
        }
        if let (Some(ext), Some(frame)) = (&self.device.image_compression, surface.frames.first()) {
            let mut compression = vk::ImageCompressionPropertiesEXT::default();
            let mut layout = vk::SubresourceLayout2EXT::default().push_next(&mut compression);
            let subresource = vk::ImageSubresource2EXT::default().image_subresource(
                vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR),
            );
            unsafe { ext.get_image_subresource_layout2(frame.image, &subresource, &mut layout) };
            // DISABLED means the driver dropped AFBC/UBWC/DCC, e.g. for the TRANSFER usage.
            log::info!(
                "Swapchain compression {:?}, fixed rate {:?}, usage {vk_usage:?}",
                compression.image_compression_flags,
                compression.image_compression_fixed_rate_flags,
            );
        }
        surface.present_wait = self.device.present_wait.clone().filter(|_| paced);
        // A swapchain shrunk to latency + 1 images misses vsyncs on 120 Hz Android.
        surface.submit_pacing = (paced && surface.present_wait.is_none()).then(|| {
            let queue = self.queue.lock().unwrap();
            super::SubmitPacing {
                device: self.device.clone(),
                timeline_semaphore: queue.timeline_semaphore,
                last_progress: Arc::clone(&queue.last_progress),
                acquired: VecDeque::new(),
            }
        });
        log::info!(
            "Swapchain {}x{}, {} images (least {}), display turn {:?}, drawn turned {transform:?}, alpha {composite_alpha:?}, usage {vk_usage:?}",
            size.width,
            size.height,
            effective_frame_count,
            capabilities.min_image_count,
            capabilities.current_transform,
        );
        surface.max_frame_latency = config.max_frame_latency;
        surface.first_present_id = surface.next_present_id;
        surface.swapchain = super::Swapchain {
            raw: raw_swapchain,
            format,
            alpha,
            usage,
            target_size,
            // Copies move it in and out of transfer layouts; shader access would need GENERAL.
            attachment_resident: !self.device.unified_image_layouts
                && (crate::TextureUsage::TARGET | crate::TextureUsage::COPY).contains(usage),
            transform,
        };
        Ok(())
    }
}
