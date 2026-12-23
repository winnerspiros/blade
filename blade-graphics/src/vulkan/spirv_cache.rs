//! SPIR-V that naga wrote on earlier runs, saved along with the driver's
//! pipeline cache, so that warm launches skip naga altogether.

use ash::vk;
use std::collections::{HashMap, HashSet};

const MAGIC: &[u8; 8] = b"BLADSPV1";
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// What pipeline creation takes from naga for one shader stage.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stage {
    pub spv: Vec<u32>,
    pub stage: vk::ShaderStageFlags,
    pub wg_size: [u32; 3],
    pub attribute_mappings: Vec<crate::VertexAttributeMapping>,
    /// This stage's share of each data group's visibility and access.
    pub groups: Vec<crate::ShaderDataInfo>,
}

impl Stage {
    fn encode(&self, out: &mut Vec<u32>) {
        out.push(self.stage.as_raw());
        out.extend(self.wg_size);
        out.push(self.attribute_mappings.len() as u32);
        for mapping in self.attribute_mappings.iter() {
            out.extend([mapping.buffer_index as u32, mapping.attribute_index as u32]);
        }
        out.push(self.groups.len() as u32);
        for group in self.groups.iter() {
            out.extend([group.visibility.bits(), group.binding_access.len() as u32]);
            out.extend(group.binding_access.iter().map(|access| access.bits()));
        }
        out.push(self.spv.len() as u32);
        out.extend_from_slice(&self.spv);
    }

    fn decode(words: &mut Words) -> Option<Self> {
        let stage = vk::ShaderStageFlags::from_raw(words.next()?);
        let wg_size = [words.next()?, words.next()?, words.next()?];
        let attribute_mappings = (0..words.next()?)
            .map(|_| {
                Some(crate::VertexAttributeMapping {
                    buffer_index: words.next()? as usize,
                    attribute_index: words.next()? as usize,
                })
            })
            .collect::<Option<_>>()?;
        let groups = (0..words.next()?)
            .map(|_| {
                let visibility = crate::ShaderVisibility::from_bits(words.next()?)?;
                let binding_access = (0..words.next()?)
                    .map(|_| crate::StorageAccess::from_bits(words.next()?))
                    .collect::<Option<_>>()?;
                Some(crate::ShaderDataInfo {
                    visibility,
                    binding_access,
                })
            })
            .collect::<Option<_>>()?;
        let len = words.next()? as usize;
        let spv = words.take(len)?.to_vec();
        // A SPIR-V header alone is 5 words.
        (len >= 5 && spv[0] == SPIRV_MAGIC).then_some(Self {
            spv,
            stage,
            wg_size,
            attribute_mappings,
            groups,
        })
    }
}

struct Words<'a>(&'a [u8]);

impl Words<'_> {
    fn take(&mut self, count: usize) -> Option<Vec<u32>> {
        (0..count).map(|_| self.next()).collect()
    }

    fn next(&mut self) -> Option<u32> {
        let (word, rest) = self.0.split_first_chunk()?;
        self.0 = rest;
        Some(u32::from_le_bytes(*word))
    }

    fn key(&mut self) -> Option<u64> {
        Some(u64::from(self.next()?) | u64::from(self.next()?) << 32)
    }
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct SpirvCache {
    /// Shaders that passed validation on some run.
    shaders: HashSet<u64>,
    stages: HashMap<u64, Stage>,
}

impl SpirvCache {
    /// Splits saved data into the driver's pipeline cache and ours.
    /// Data that isn't ours goes to the driver; a damaged cache is dropped.
    pub fn load(data: &[u8]) -> (&[u8], Self) {
        let Some(rest) = data.strip_prefix(MAGIC) else {
            return (data, Self::default());
        };
        let mut words = Words(rest);
        let Some(driver_len) = words.next() else {
            return (&[], Self::default());
        };
        let Some(driver) = words.0.get(..driver_len as usize) else {
            return (&[], Self::default());
        };
        words.0 = &words.0[driver.len()..];
        (driver, Self::decode(words).unwrap_or_default())
    }

    fn decode(mut words: Words) -> Option<Self> {
        let checksum = words.key()?;
        let mut hasher = crate::util::StableHasher::new();
        hasher.write(words.0);
        if hasher.finish() != checksum {
            return None;
        }
        let shaders = (0..words.next()?)
            .map(|_| words.key())
            .collect::<Option<_>>()?;
        let stages = (0..words.next()?)
            .map(|_| Some((words.key()?, Stage::decode(&mut words)?)))
            .collect::<Option<_>>()?;
        words.0.is_empty().then_some(Self { shaders, stages })
    }

    pub fn save(&self, driver: &[u8]) -> Vec<u8> {
        let mut words = vec![self.shaders.len() as u32];
        for &key in self.shaders.iter() {
            words.extend([key as u32, (key >> 32) as u32]);
        }
        words.push(self.stages.len() as u32);
        for (&key, stage) in self.stages.iter() {
            words.extend([key as u32, (key >> 32) as u32]);
            stage.encode(&mut words);
        }
        let body = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut hasher = crate::util::StableHasher::new();
        hasher.write(&body);
        let checksum = hasher.finish();

        let mut out = MAGIC.to_vec();
        out.extend((driver.len() as u32).to_le_bytes());
        out.extend_from_slice(driver);
        out.extend((checksum as u32).to_le_bytes());
        out.extend(((checksum >> 32) as u32).to_le_bytes());
        out.extend(body);
        out
    }

    pub fn knows_shader(&self, shader_key: u64) -> bool {
        self.shaders.contains(&shader_key)
    }

    pub fn get(&self, key: u64) -> Option<Stage> {
        self.stages.get(&key).cloned()
    }

    pub fn insert(&mut self, shader_key: u64, key: u64, stage: Stage) {
        self.shaders.insert(shader_key);
        self.stages.insert(key, stage);
    }
}

#[cfg(test)]
mod tests {
    use super::{SpirvCache, Stage};
    use ash::vk;

    fn cache() -> SpirvCache {
        let mut cache = SpirvCache::default();
        let stage = Stage {
            spv: vec![super::SPIRV_MAGIC, 0x0001_0300, 0, 8, 0, 0x0002_0011],
            stage: vk::ShaderStageFlags::VERTEX,
            wg_size: [0; 3],
            attribute_mappings: vec![crate::VertexAttributeMapping {
                buffer_index: 1,
                attribute_index: 2,
            }],
            groups: vec![crate::ShaderDataInfo {
                visibility: crate::ShaderVisibility::VERTEX,
                binding_access: vec![crate::StorageAccess::LOAD].into(),
            }],
        };
        cache.insert(7, 42, stage);
        cache
    }

    #[test]
    fn hit_after_round_trip() {
        let driver = [1u8, 2, 3];
        let data = cache().save(&driver);
        let (loaded_driver, loaded) = SpirvCache::load(&data);
        assert_eq!(loaded_driver, driver);
        assert_eq!(loaded, cache());
        assert!(loaded.knows_shader(7));
        assert_eq!(loaded.get(42), cache().get(42));
    }

    #[test]
    fn miss_on_unknown_keys_and_foreign_data() {
        assert!(cache().get(43).is_none());
        assert!(!cache().knows_shader(8));
        // A driver cache saved before this format still reaches the driver.
        let (driver, loaded) = SpirvCache::load(&[32, 0, 0, 0, 1]);
        assert_eq!(driver, [32, 0, 0, 0, 1]);
        assert_eq!(loaded, SpirvCache::default());
    }

    #[test]
    fn corruption_is_dropped() {
        let data = cache().save(&[1, 2, 3]);
        for index in 0..data.len() {
            let mut damaged = data.clone();
            damaged[index] ^= 0x10;
            let (_, loaded) = SpirvCache::load(&damaged);
            assert!(loaded == cache() || loaded == SpirvCache::default());
            // Only damage to the driver's part keeps ours.
            assert_eq!(loaded == cache(), (12..15).contains(&index));
        }
        for len in 0..data.len() {
            assert_eq!(SpirvCache::load(&data[..len]).1, SpirvCache::default());
        }
        // A sound checksum over a non-SPIR-V module is still rejected.
        let mut bad = cache();
        bad.stages.get_mut(&42).unwrap().spv[0] = 0;
        assert_eq!(SpirvCache::load(&bad.save(&[])).1, SpirvCache::default());
    }

    #[test]
    fn warm_context_skips_naga() {
        use crate::traits::ShaderDevice as _;
        const SOURCE: &str = "
            struct Params { scale: f32 }
            var<uniform> params: Params;
            var<storage, read_write> output: array<f32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                output[id.x] = params.scale * f32(id.x);
            }";
        let layout = crate::ShaderDataLayout {
            bindings: vec![
                ("params", crate::ShaderBinding::Plain { size: 4 }),
                ("output", crate::ShaderBinding::Buffer),
            ],
        };
        let run = |pipeline_cache| {
            let desc = crate::ContextDesc {
                pipeline_cache,
                ..Default::default()
            };
            let context = unsafe { crate::Context::init(desc) }.ok()?;
            let start = std::time::Instant::now();
            let shader = context.create_shader(crate::ShaderDesc {
                source: SOURCE,
                naga_module: None,
            });
            let mut pipeline = context.create_compute_pipeline(crate::ComputePipelineDesc {
                name: "cached",
                data_layouts: &[&layout],
                compute: shader.at("main"),
                full_subgroup_size: None,
            });
            let elapsed = start.elapsed();
            context.destroy_compute_pipeline(&mut pipeline);
            Some((
                context.pipeline_cache_data(),
                shader.naga.get().is_some(),
                elapsed,
            ))
        };
        let Some((data, cold_parsed, cold)) = run(Vec::new()) else {
            eprintln!("No Vulkan device, skipping");
            return;
        };
        let (_, warm_parsed, warm) = run(data).unwrap();
        assert!(cold_parsed && !warm_parsed);
        eprintln!("Shader and pipeline setup: cold {cold:?}, warm {warm:?}");
    }
}
