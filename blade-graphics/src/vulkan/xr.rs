//! The XR types of the Vulkan backend, which `crate::xr` exports.

use ash::vk::{self, Handle as _};
use openxr as xr;

pub use super::xr_ext::{
    DepthImage, EnvironmentDepth, Passthrough, PassthroughColorMap, PassthroughStyle,
};

pub struct Surface {
    pub(super) raw: openxr::Swapchain<openxr::Vulkan>,
    pub(super) frames: Vec<super::InternalFrame>,
    pub(super) swapchain: super::Swapchain,
    pub(super) view_count: u32,
}

pub(crate) struct SessionState {
    pub instance: xr::Instance,
    pub system_id: xr::SystemId,
    pub session: xr::Session<xr::Vulkan>,
    pub frame_wait: xr::FrameWaiter,
    pub frame_stream: xr::FrameStream<xr::Vulkan>,
    pub view_type: xr::ViewConfigurationType,
    /// The blend mode of the frames that `Surface::acquire_frame` begins,
    /// the first that the runtime lists.
    pub environment_blend_mode: xr::EnvironmentBlendMode,
    /// Every blend mode that the runtime supports, in its order of
    /// preference.
    pub environment_blend_modes: Vec<xr::EnvironmentBlendMode>,
    /// The base space of the views, and of the layers that don't name one.
    pub space: Option<xr::Space>,
    pub predicted_display_time: Option<xr::Time>,
}

/// An XR frame, from `Context::xr_begin_frame` to `Context::xr_end_frame`,
/// which takes it, with the composition layers that make it up.
#[must_use = "an XR frame has to be ended with `Context::xr_end_frame`"]
#[derive(Debug)]
pub struct Frame {
    pub(super) display_time: xr::Time,
    pub(super) view_count: u32,
    pub(super) views: [crate::xr::View; super::MAX_XR_VIEWS],
}

impl Frame {
    /// When the frame is expected to be displayed, which the views are
    /// predicted for.
    pub fn display_time(&self) -> xr::Time {
        self.display_time
    }

    /// The views of the eyes at the display time, in the base space.
    pub fn views(&self) -> &[crate::xr::View] {
        &self.views[..self.view_count as usize]
    }
}

/// An image of an XR swapchain, acquired with `Surface::acquire_image` and
/// held until `Surface::release_image`.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub(super) index: u32,
    pub(super) internal: super::InternalFrame,
    pub(super) swapchain: super::Swapchain,
    pub(super) layer_count: u32,
}

impl Image {
    /// The whole image, with all of its array layers.
    pub fn texture(&self) -> super::Texture {
        super::Texture {
            raw: self.internal.image,
            memory_handle: !0,
            target_size: self.swapchain.target_size,
            format: self.swapchain.format,
            external: None,
            attachment_resident: false,
        }
    }

    /// A view of all of the array layers.
    pub fn texture_view(&self) -> super::TextureView {
        super::TextureView {
            raw: self.internal.view,
            target_size: self.swapchain.target_size,
            aspects: crate::TexelAspects::COLOR,
            attachment_resident: false,
        }
    }

    /// A view of one array layer, such as that of one eye.
    pub fn layer_view(&self, layer: u32) -> super::TextureView {
        assert!(
            layer < self.layer_count,
            "XR swapchain layer {layer} is out of range"
        );
        super::TextureView {
            raw: self.internal.xr_views[layer as usize],
            target_size: self.swapchain.target_size,
            aspects: crate::TexelAspects::COLOR,
            attachment_resident: false,
        }
    }
}

/// A projection layer: one view per array layer of the swapchain, rendered
/// from those views.
pub struct ProjectionLayer<'a> {
    pub surface: &'a Surface,
    /// The views it was rendered from, or those of the frame it ends.
    pub views: Option<&'a [crate::xr::View]>,
    /// The space of the views, or the base space.
    pub space: Option<&'a xr::Space>,
    pub flags: crate::xr::LayerFlags,
}

/// A quad layer: a flat rectangle placed in a space, such as a HUD in the
/// view space, which the compositor samples directly.
pub struct QuadLayer<'a> {
    pub surface: &'a Surface,
    /// The array layer of the swapchain that it shows.
    pub array_index: u32,
    /// The space of the pose, or the base space.
    pub space: Option<&'a xr::Space>,
    /// The center of the quad, which faces along +Z of its orientation.
    pub pose: crate::xr::Pose,
    /// Width and height, in meters.
    pub size: [f32; 2],
    pub eye_visibility: crate::xr::EyeVisibility,
    pub flags: crate::xr::LayerFlags,
}

/// Any other composition layer that the runtime takes, such as that of
/// `XR_FB_passthrough`, as its raw OpenXR structure.
#[derive(Clone, Copy)]
pub struct RawLayer<'a> {
    pub(super) header: &'a xr::sys::CompositionLayerBaseHeader,
}

impl<'a> RawLayer<'a> {
    /// # Safety
    ///
    /// `header` has to be the start of a complete OpenXR composition layer
    /// structure, whose handles and chained structures stay valid until
    /// `Context::xr_end_frame` returns.
    pub unsafe fn new(header: &'a xr::sys::CompositionLayerBaseHeader) -> Self {
        Self { header }
    }
}

/// One composition layer of an XR frame. The layers of a frame are
/// composited in order, the first at the back.
pub enum Layer<'a> {
    Projection(ProjectionLayer<'a>),
    Quad(QuadLayer<'a>),
    Raw(RawLayer<'a>),
}

impl crate::xr::Surface {
    /// Begin the next XR frame and acquire an image of this swapchain for
    /// it, whose views are all the frame has: `CommandEncoder::present`
    /// ends the frame with one projection layer of it. For more layers,
    /// use `Context::xr_begin_frame` and `Context::xr_end_frame`.
    pub fn acquire_frame(&mut self, context: &super::Context) -> Option<super::Frame> {
        let frame = context.xr_begin_frame()?;
        let Some(image) = self.acquire_image() else {
            // The frame has begun, so it ends, with nothing in it.
            let _ = context.xr_end_frame(frame, context.xr_default_blend_mode(), &[]);
            return None;
        };
        let xr_view_count = frame.view_count.min(self.view_count);
        if frame.view_count > self.view_count {
            log::warn!(
                "OpenXR returned {} views, truncating to {}",
                frame.view_count,
                self.view_count
            );
        }
        Some(super::Frame {
            internal: image.internal,
            swapchain: self.swapchain,
            image_index: Some(image.index),
            present_id: 0,
            xr_swapchain: (&mut self.raw as *mut xr::Swapchain<xr::Vulkan>) as usize,
            xr_view_count,
            xr_views: frame.views,
        })
    }

    /// Acquire the next image of the swapchain, and wait until it can be
    /// rendered to. It has to be released with `release_image` after the
    /// work that renders to it is submitted, and before the frame that
    /// shows it ends.
    pub fn acquire_image(&mut self) -> Option<crate::xr::Image> {
        let image_index = self.raw.acquire_image().ok()?;
        if let Err(e) = self.raw.wait_image(xr::Duration::INFINITE) {
            // Acquired, so it goes back.
            log::error!("XR swapchain image wait failed: {e}");
            let _ = self.raw.release_image();
            return None;
        }
        Some(crate::xr::Image {
            index: image_index,
            internal: self.frames[image_index as usize],
            swapchain: self.swapchain,
            layer_count: self.view_count,
        })
    }

    /// Release the image of `acquire_image`.
    pub fn release_image(&mut self) {
        self.raw.release_image().unwrap();
    }

    pub fn release_frame(&mut self) {
        self.release_image();
    }

    pub fn extent(&self) -> crate::Extent {
        crate::Extent {
            width: self.swapchain.target_size[0] as u32,
            height: self.swapchain.target_size[1] as u32,
            depth: 1,
        }
    }

    pub fn view_count(&self) -> u32 {
        self.view_count
    }

    pub fn format(&self) -> crate::TextureFormat {
        self.swapchain.format
    }

    pub fn info(&self) -> crate::SurfaceInfo {
        crate::SurfaceInfo {
            format: self.swapchain.format,
            alpha: self.swapchain.alpha,
            usage: self.swapchain.usage,
            transform: crate::SurfaceTransform::Identity,
        }
    }

    pub fn swapchain(&self) -> &xr::Swapchain<xr::Vulkan> {
        &self.raw
    }
}

impl super::Context {
    pub(super) fn present_xr(
        &self,
        swapchain: usize,
        view_count: u32,
        target_size: [u16; 2],
        views: [crate::xr::View; super::MAX_XR_VIEWS],
    ) {
        let swapchain = unsafe { &mut *(swapchain as *mut xr::Swapchain<xr::Vulkan>) };
        swapchain.release_image().unwrap();

        let xr_state = self.xr.as_ref().expect("XR is not enabled in this context");
        let mut xr_state = xr_state.lock().unwrap();
        let environment_blend_mode = xr_state.environment_blend_mode;
        let space = xr_state.space.take().expect("XR space is not initialized");
        let predicted_display_time = xr_state
            .predicted_display_time
            .expect("XR frame timing is not initialized");
        let projection_views =
            xr_projection_layer_views(swapchain, &views[..view_count as usize], target_size);
        match xr_state.frame_stream.end(
            predicted_display_time,
            environment_blend_mode,
            &[&xr::CompositionLayerProjection::new()
                .space(&space)
                .views(&projection_views)],
        ) {
            Ok(()) => {}
            Err(xr::sys::Result::ERROR_POSE_INVALID) => {
                // Tracking was lost between frame acquire and
                // present — transient, safe to ignore.
                log::warn!("XR frame end: pose invalid (tracking lost?)");
            }
            Err(e) => panic!("XR frame end failed: {e}"),
        }
        xr_state.space = Some(space);
    }

    /// Wait for the runtime to be ready for the next XR frame, and begin it.
    ///
    /// Returns `None` when the runtime doesn't want the frame rendered, in
    /// which case it is already ended. Otherwise the frame has to be ended
    /// with `xr_end_frame`, after the images it shows are released.
    pub fn xr_begin_frame(&self) -> Option<crate::xr::Frame> {
        let xr_state = self.xr.as_ref()?;
        let mut xr = xr_state.lock().unwrap();
        let frame_state = xr.frame_wait.wait().ok()?;
        xr.frame_stream.begin().ok()?;
        let display_time = frame_state.predicted_display_time;
        if !frame_state.should_render {
            xr.predicted_display_time = None;
            let environment_blend_mode = xr.environment_blend_mode;
            xr.frame_stream
                .end(display_time, environment_blend_mode, &[])
                .ok()?;
            return None;
        }
        let located = match xr.space.as_ref() {
            Some(space) => xr
                .session
                .locate_views(xr.view_type, display_time, space)
                .map(|(_, views)| views),
            None => Err(xr::sys::Result::ERROR_HANDLE_INVALID),
        };
        let located = match located {
            Ok(located) => located,
            Err(e) => {
                // The frame has begun, so it ends, with nothing in it.
                log::warn!("XR views can't be located: {e}");
                xr.predicted_display_time = None;
                let environment_blend_mode = xr.environment_blend_mode;
                let _ = xr
                    .frame_stream
                    .end(display_time, environment_blend_mode, &[]);
                return None;
            }
        };
        // Kept after the frame ends, for `xr_locate_space` in between frames.
        xr.predicted_display_time = Some(display_time);
        let mut views = [crate::xr::View::default(); super::MAX_XR_VIEWS];
        let view_count = located.len().min(super::MAX_XR_VIEWS);
        for (out, view) in views.iter_mut().zip(&located) {
            *out = crate::xr::View {
                pose: pose_from_xr(view.pose),
                fov: crate::xr::Fov {
                    angle_left: view.fov.angle_left,
                    angle_right: view.fov.angle_right,
                    angle_up: view.fov.angle_up,
                    angle_down: view.fov.angle_down,
                },
            };
        }
        Some(crate::xr::Frame {
            display_time,
            view_count: view_count as u32,
            views,
        })
    }

    /// The blend mode that the runtime prefers, which `xr::Surface::acquire_frame`
    /// ends its frames with.
    pub fn xr_default_blend_mode(&self) -> crate::xr::BlendMode {
        self.xr_blend_modes()
            .first()
            .copied()
            .unwrap_or(crate::xr::BlendMode::Opaque)
    }

    /// The blend modes that `xr_end_frame` can take, in the order that the
    /// runtime prefers them.
    pub fn xr_blend_modes(&self) -> Vec<crate::xr::BlendMode> {
        let Some(xr) = self.xr.as_ref() else {
            return Vec::new();
        };
        let xr = xr.lock().unwrap();
        xr.environment_blend_modes
            .iter()
            .filter_map(|&mode| match mode {
                xr::EnvironmentBlendMode::OPAQUE => Some(crate::xr::BlendMode::Opaque),
                xr::EnvironmentBlendMode::ADDITIVE => Some(crate::xr::BlendMode::Additive),
                xr::EnvironmentBlendMode::ALPHA_BLEND => Some(crate::xr::BlendMode::AlphaBlend),
                _ => None,
            })
            .collect()
    }

    /// End an XR frame with its composition layers, back to front, blended
    /// with the world by `blend_mode`.
    ///
    /// The swapchain images that the layers show have to be released, after
    /// the work that renders to them is submitted.
    pub fn xr_end_frame(
        &self,
        frame: crate::xr::Frame,
        blend_mode: crate::xr::BlendMode,
        layers: &[crate::xr::Layer],
    ) -> xr::Result<()> {
        let xr_state = self.xr.as_ref().expect("XR is not enabled in this context");
        let mut xr_state = xr_state.lock().unwrap();
        let base_space = xr_state.space.take().expect("XR space is not initialized");
        let result = {
            // The views of every projection layer, which their layers point to.
            let projection_views = layers
                .iter()
                .map(|layer| match *layer {
                    crate::xr::Layer::Projection(ref projection) => {
                        // One view per array layer of the swapchain.
                        let views = projection.views.unwrap_or(frame.views());
                        let count = views.len().min(projection.surface.view_count as usize);
                        xr_projection_layer_views(
                            &projection.surface.raw,
                            &views[..count],
                            projection.surface.swapchain.target_size,
                        )
                    }
                    _ => Vec::new(),
                })
                .collect::<Vec<_>>();
            let mut projections = Vec::new();
            let mut quads = Vec::new();
            for (layer, views) in layers.iter().zip(&projection_views) {
                match *layer {
                    crate::xr::Layer::Projection(ref projection) => {
                        projections.push(
                            xr::CompositionLayerProjection::new()
                                .layer_flags(map_xr_layer_flags(projection.flags))
                                .space(projection.space.unwrap_or(&base_space))
                                .views(views),
                        );
                    }
                    crate::xr::Layer::Quad(ref quad) => {
                        assert!(
                            quad.array_index < quad.surface.view_count,
                            "XR quad layer {} is past the {} layers of its swapchain",
                            quad.array_index,
                            quad.surface.view_count
                        );
                        let [width, height] = quad.surface.swapchain.target_size;
                        quads.push(
                            xr::CompositionLayerQuad::new()
                                .layer_flags(map_xr_layer_flags(quad.flags))
                                .space(quad.space.unwrap_or(&base_space))
                                .eye_visibility(match quad.eye_visibility {
                                    crate::xr::EyeVisibility::Both => xr::EyeVisibility::BOTH,
                                    crate::xr::EyeVisibility::Left => xr::EyeVisibility::LEFT,
                                    crate::xr::EyeVisibility::Right => xr::EyeVisibility::RIGHT,
                                })
                                .sub_image(
                                    xr::SwapchainSubImage::new()
                                        .swapchain(&quad.surface.raw)
                                        .image_array_index(quad.array_index)
                                        .image_rect(xr::Rect2Di {
                                            offset: xr::Offset2Di { x: 0, y: 0 },
                                            extent: xr::Extent2Di {
                                                width: width as i32,
                                                height: height as i32,
                                            },
                                        }),
                                )
                                .pose(pose_to_xr(quad.pose))
                                .size(xr::Extent2Df {
                                    width: quad.size[0],
                                    height: quad.size[1],
                                }),
                        );
                    }
                    crate::xr::Layer::Raw(_) => {}
                }
            }
            let (mut next_projection, mut next_quad) = (projections.iter(), quads.iter());
            let headers = layers
                .iter()
                .map(|layer| -> &xr::CompositionLayerBase<'_, xr::Vulkan> {
                    match *layer {
                        crate::xr::Layer::Projection(_) => next_projection.next().unwrap(),
                        crate::xr::Layer::Quad(_) => next_quad.next().unwrap(),
                        // `CompositionLayerBase` is a transparent wrapper of
                        // the header, which `xr::RawLayer::new` vouches for.
                        crate::xr::Layer::Raw(raw) => unsafe {
                            &*(raw.header as *const xr::sys::CompositionLayerBaseHeader
                                as *const xr::CompositionLayerBase<'_, xr::Vulkan>)
                        },
                    }
                })
                .collect::<Vec<_>>();
            let mode = match blend_mode {
                crate::xr::BlendMode::Opaque => xr::EnvironmentBlendMode::OPAQUE,
                crate::xr::BlendMode::Additive => xr::EnvironmentBlendMode::ADDITIVE,
                crate::xr::BlendMode::AlphaBlend => xr::EnvironmentBlendMode::ALPHA_BLEND,
            };
            xr_state
                .frame_stream
                .end(frame.display_time, mode, &headers)
        };
        xr_state.space = Some(base_space);
        match result {
            // Tracking was lost since the frame began, which passes.
            Err(xr::sys::Result::ERROR_POSE_INVALID) => {
                log::warn!("XR frame end: pose invalid (tracking lost?)");
                Ok(())
            }
            other => other,
        }
    }

    /// Surface configuration matching what the XR runtime recommends.
    pub fn xr_recommended_surface_config(
        &self,
        view_type: xr::ViewConfigurationType,
    ) -> Option<crate::xr::SurfaceConfig> {
        let xr = self.xr.as_ref()?;
        let xr = xr.lock().unwrap();
        let views = xr
            .instance
            .enumerate_view_configuration_views(xr.system_id, view_type)
            .ok()?;
        let first = *views.first()?;
        let view_count = (views.len() as u32).min(super::MAX_XR_VIEWS as u32);
        Some(crate::xr::SurfaceConfig {
            size: crate::Extent {
                width: first.recommended_image_rect_width,
                height: first.recommended_image_rect_height,
                depth: 1,
            },
            usage: crate::TextureUsage::TARGET,
            //Note: a plain swapchain format is the one XR runtimes are
            // happiest with, and it means we do the encoding ourselves.
            color_space: crate::ColorSpace::Srgb,
            view_count,
        })
    }

    pub fn create_xr_surface(&self) -> Option<crate::xr::Surface> {
        let config =
            self.xr_recommended_surface_config(xr::ViewConfigurationType::PRIMARY_STEREO)?;
        self.create_xr_surface_configured(config)
    }

    pub fn create_xr_surface_configured(
        &self,
        config: crate::xr::SurfaceConfig,
    ) -> Option<crate::xr::Surface> {
        let xr = self.xr.as_ref()?;
        let mut surface = {
            let xr = xr.lock().unwrap();
            let (raw_format, format) = select_xr_swapchain_format(&xr.session, config.color_space);
            let raw = xr
                .session
                .create_swapchain(&xr::SwapchainCreateInfo {
                    create_flags: xr::SwapchainCreateFlags::EMPTY,
                    usage_flags: xr_swapchain_usage(config.usage),
                    format: raw_format,
                    sample_count: 1,
                    width: config.size.width,
                    height: config.size.height,
                    face_count: 1,
                    array_size: config.view_count.max(1),
                    mip_count: 1,
                })
                .ok()?;
            crate::xr::Surface {
                raw,
                frames: Vec::new(),
                swapchain: super::Swapchain {
                    raw: vk::SwapchainKHR::null(),
                    format,
                    alpha: crate::AlphaMode::Ignored,
                    usage: config.usage,
                    target_size: [config.size.width as u16, config.size.height as u16],
                    attachment_resident: false,
                    transform: crate::SurfaceTransform::Identity,
                },
                view_count: config.view_count.max(1),
            }
        };
        self.reconfigure_xr_surface(&mut surface, config);
        Some(surface)
    }

    pub fn destroy_xr_surface(&self, surface: &mut crate::xr::Surface) {
        for frame in surface.frames.drain(..) {
            for view in frame.xr_views {
                if view != vk::ImageView::null() {
                    unsafe { self.device.core.destroy_image_view(view, None) };
                }
            }
            unsafe {
                self.device.core.destroy_image_view(frame.view, None);
                self.device
                    .core
                    .destroy_semaphore(frame.acquire_semaphore, None);
                self.device
                    .core
                    .destroy_semaphore(frame.present_semaphore, None);
            }
        }
    }

    fn reconfigure_xr_surface(
        &self,
        surface: &mut crate::xr::Surface,
        config: crate::xr::SurfaceConfig,
    ) {
        self.destroy_xr_surface(surface);
        let xr = self.xr.as_ref().expect("XR is not enabled in this context");
        let xr = xr.lock().unwrap();
        assert!(
            config.view_count as usize <= super::MAX_XR_VIEWS,
            "XR view count {} exceeds MAX_XR_VIEWS={}",
            config.view_count,
            super::MAX_XR_VIEWS
        );
        let (raw_format, format) = select_xr_swapchain_format(&xr.session, config.color_space);

        let new_handle = xr
            .session
            .create_swapchain(&xr::SwapchainCreateInfo {
                create_flags: xr::SwapchainCreateFlags::EMPTY,
                usage_flags: xr_swapchain_usage(config.usage),
                format: raw_format,
                sample_count: 1,
                width: config.size.width,
                height: config.size.height,
                face_count: 1,
                array_size: config.view_count.max(1),
                mip_count: 1,
            })
            .unwrap();
        surface.raw = new_handle;

        let target_size = [config.size.width as u16, config.size.height as u16];
        let view_type = if config.view_count > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: config.view_count.max(1),
        };

        for raw_image in surface.raw.enumerate_images().unwrap() {
            let image = vk::Image::from_raw(raw_image);
            let view_create_info = vk::ImageViewCreateInfo {
                image,
                view_type,
                format: super::map_texture_format(format),
                subresource_range,
                ..Default::default()
            };
            let view = unsafe {
                self.device
                    .core
                    .create_image_view(&view_create_info, None)
                    .unwrap()
            };
            let mut xr_views = [vk::ImageView::null(); super::MAX_XR_VIEWS];
            for eye in 0..config.view_count.max(1) {
                let xr_view_info = vk::ImageViewCreateInfo {
                    image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: super::map_texture_format(format),
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: eye,
                        layer_count: 1,
                    },
                    ..Default::default()
                };
                let xr_view = unsafe {
                    self.device
                        .core
                        .create_image_view(&xr_view_info, None)
                        .unwrap()
                };
                xr_views[eye as usize] = xr_view;
            }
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
                xr_views,
            });
        }

        surface.swapchain = super::Swapchain {
            raw: vk::SwapchainKHR::null(),
            format,
            alpha: crate::AlphaMode::Ignored,
            usage: config.usage,
            target_size,
            attachment_resident: false,
            transform: crate::SurfaceTransform::Identity,
        };
        surface.view_count = config.view_count.max(1);
    }
}

fn xr_projection_layer_views<'a>(
    swapchain: &'a xr::Swapchain<xr::Vulkan>,
    views: &'a [crate::xr::View],
    target_size: [u16; 2],
) -> Vec<xr::CompositionLayerProjectionView<'a, xr::Vulkan>> {
    let rect = xr::Rect2Di {
        offset: xr::Offset2Di { x: 0, y: 0 },
        extent: xr::Extent2Di {
            width: target_size[0] as _,
            height: target_size[1] as _,
        },
    };
    views
        .iter()
        .enumerate()
        .map(|(i, view)| {
            xr::CompositionLayerProjectionView::new()
                .pose(xr::Posef {
                    orientation: xr::Quaternionf {
                        x: view.pose.orientation[0],
                        y: view.pose.orientation[1],
                        z: view.pose.orientation[2],
                        w: view.pose.orientation[3],
                    },
                    position: xr::Vector3f {
                        x: view.pose.position[0],
                        y: view.pose.position[1],
                        z: view.pose.position[2],
                    },
                })
                .fov(xr::Fovf {
                    angle_left: view.fov.angle_left,
                    angle_right: view.fov.angle_right,
                    angle_up: view.fov.angle_up,
                    angle_down: view.fov.angle_down,
                })
                .sub_image(
                    xr::SwapchainSubImage::new()
                        .swapchain(swapchain)
                        .image_array_index(i as u32)
                        .image_rect(rect),
                )
        })
        .collect()
}

fn xr_swapchain_usage(usage: crate::TextureUsage) -> xr::SwapchainUsageFlags {
    let mut out = xr::SwapchainUsageFlags::EMPTY;
    if usage.contains(crate::TextureUsage::TARGET) {
        out |= xr::SwapchainUsageFlags::COLOR_ATTACHMENT;
    }
    if usage.contains(crate::TextureUsage::RESOURCE) {
        out |= xr::SwapchainUsageFlags::SAMPLED;
    }
    if usage.contains(crate::TextureUsage::STORAGE) {
        out |= xr::SwapchainUsageFlags::UNORDERED_ACCESS;
    }
    if out.is_empty() {
        out = xr::SwapchainUsageFlags::COLOR_ATTACHMENT;
    }
    out
}

fn texture_format_from_xr_raw(raw: u32) -> Option<crate::TextureFormat> {
    let format = vk::Format::from_raw(raw as i32);
    Some(match format {
        vk::Format::R8G8B8A8_UNORM => crate::TextureFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_SRGB => crate::TextureFormat::Rgba8UnormSrgb,
        vk::Format::B8G8R8A8_UNORM => crate::TextureFormat::Bgra8Unorm,
        vk::Format::B8G8R8A8_SRGB => crate::TextureFormat::Bgra8UnormSrgb,
        _ => return None,
    })
}

fn select_xr_swapchain_format(
    session: &xr::Session<xr::Vulkan>,
    color_space: crate::ColorSpace,
) -> (u32, crate::TextureFormat) {
    let formats = session.enumerate_swapchain_formats().unwrap();
    let mut linear_candidate = None;
    let mut srgb_candidate = None;
    for raw in formats {
        if let Some(format) = texture_format_from_xr_raw(raw) {
            match format {
                crate::TextureFormat::Rgba8Unorm | crate::TextureFormat::Bgra8Unorm
                    if linear_candidate.is_none() =>
                {
                    linear_candidate = Some((raw, format));
                }
                crate::TextureFormat::Rgba8UnormSrgb | crate::TextureFormat::Bgra8UnormSrgb
                    if srgb_candidate.is_none() =>
                {
                    srgb_candidate = Some((raw, format));
                }
                _ => {}
            }
        }
    }
    // Unlike a window surface, an XR swapchain can't declare a color space:
    // the runtime linearizes the sRGB formats and passes the plain ones
    // through to the compositor. So the format is what honors the request.
    match color_space {
        crate::ColorSpace::Linear => srgb_candidate.or(linear_candidate),
        crate::ColorSpace::Srgb => linear_candidate.or(srgb_candidate),
    }
    .expect("No compatible XR swapchain format available")
}

pub(super) fn pose_from_xr(pose: xr::Posef) -> crate::xr::Pose {
    crate::xr::Pose {
        orientation: [
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ],
        position: [pose.position.x, pose.position.y, pose.position.z],
    }
}

fn pose_to_xr(pose: crate::xr::Pose) -> xr::Posef {
    let [x, y, z, w] = pose.orientation;
    let [px, py, pz] = pose.position;
    xr::Posef {
        orientation: xr::Quaternionf { x, y, z, w },
        position: xr::Vector3f {
            x: px,
            y: py,
            z: pz,
        },
    }
}

fn map_xr_layer_flags(flags: crate::xr::LayerFlags) -> xr::CompositionLayerFlags {
    let mut out = xr::CompositionLayerFlags::EMPTY;
    if flags.contains(crate::xr::LayerFlags::BLEND_SOURCE_ALPHA) {
        out |= xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA;
    }
    if flags.contains(crate::xr::LayerFlags::UNPREMULTIPLIED_ALPHA) {
        out |= xr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA;
    }
    if flags.contains(crate::xr::LayerFlags::CORRECT_CHROMATIC_ABERRATION) {
        out |= xr::CompositionLayerFlags::CORRECT_CHROMATIC_ABERRATION;
    }
    out
}
