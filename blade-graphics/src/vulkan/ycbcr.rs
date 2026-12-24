//! A texture and its sampler that naga writes as two variables at one binding, made one
//! combined image sampler: Vulkan reads an immutable Y'CbCr sampler only through those.

const OP_NAME: u32 = 5;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_DECORATE: u32 = 71;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE: u32 = 100;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const UNIFORM_CONSTANT: u32 = 0;

fn instructions(spv: &[u32]) -> Vec<&[u32]> {
    let mut at = 5;
    let mut all = Vec::new();
    while at < spv.len() {
        let count = (spv[at] >> 16).max(1) as usize;
        all.push(&spv[at..at + count]);
        at += count;
    }
    all
}

/// Rewrites the module so the texture variable at `set` and `binding` is a combined image
/// sampler, each sample through it loads it whole, and its sampler variable is gone.
pub(super) fn combine(spv: &mut Vec<u32>, set: u32, binding: u32) {
    let all = instructions(spv);
    let op = |i: &[u32]| i[0] & 0xffff;
    let decorated = |kind: u32, value: u32| {
        all.iter()
            .filter(move |i| op(i) == OP_DECORATE && i.len() == 4 && i[2] == kind && i[3] == value)
            .map(|i| i[1])
    };
    let at_binding = decorated(DECORATION_DESCRIPTOR_SET, set)
        .filter(|&id| decorated(DECORATION_BINDING, binding).any(|b| b == id))
        .collect::<Vec<_>>();
    let pointee = |pointer: u32| {
        all.iter()
            .find(|i| op(i) == OP_TYPE_POINTER && i[1] == pointer)
            .map(|i| i[3])
            .unwrap()
    };
    let is_sampler = |ty: u32| all.iter().any(|i| op(i) == OP_TYPE_SAMPLER && i[1] == ty);
    let (mut texture, mut sampler) = (None, None);
    for i in all
        .iter()
        .filter(|i| op(i) == OP_VARIABLE && at_binding.contains(&i[2]))
    {
        if is_sampler(pointee(i[1])) {
            sampler = Some(i[2]);
        } else {
            texture = Some((i[2], pointee(i[1])));
        }
    }
    let (texture, sampler) = match (texture, sampler) {
        // A stage that reads neither, such as the vertex stage, has nothing to combine.
        (None, None) => return,
        (Some(texture), Some(sampler)) => (texture, sampler),
        _ => panic!("Y'CbCr binding {set}:{binding} needs its texture and sampler used together"),
    };
    let (texture, image_type) = texture;
    let sampled = all
        .iter()
        .find(|i| op(i) == OP_TYPE_SAMPLED_IMAGE && i[2] == image_type)
        .map(|i| i[1])
        .expect("a Y'CbCr texture must be sampled");
    let mut bound = spv[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    let pointer = fresh();
    let mut out = spv[..5].to_vec();
    let mut sampler_loads = Vec::new();
    for i in &all {
        match op(i) {
            OP_NAME | OP_DECORATE if i[1] == sampler => {}
            OP_VARIABLE if i[2] == sampler => {}
            // naga may declare the sampled image type late: it moves up to the variable.
            OP_TYPE_SAMPLED_IMAGE if i[1] == sampled => {}
            OP_VARIABLE if i[2] == texture => out.extend([
                (3 << 16) | OP_TYPE_SAMPLED_IMAGE,
                sampled,
                image_type,
                (4 << 16) | OP_TYPE_POINTER,
                pointer,
                UNIFORM_CONSTANT,
                sampled,
                i[0],
                pointer,
                i[2],
                i[3],
            ]),
            OP_LOAD if i[3] == sampler => sampler_loads.push(i[2]),
            OP_LOAD if i[3] == texture => {
                let whole = fresh();
                out.extend([(4 << 16) | OP_LOAD, sampled, whole, texture]);
                out.extend([(4 << 16) | OP_IMAGE, i[1], i[2], whole]);
            }
            OP_SAMPLED_IMAGE if sampler_loads.contains(&i[4]) => {
                out.extend([(4 << 16) | OP_LOAD, i[1], i[2], texture]);
            }
            _ => out.extend_from_slice(i),
        }
    }
    out[3] = bound;
    *spv = out;
}

#[cfg(test)]
mod tests {
    use naga::back::spv;

    #[test]
    fn sampler_folds_into_its_texture() {
        let source = "
            var frame: texture_2d<f32>;
            var frame_sampler: sampler;
            @fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
                return textureSampleLevel(frame, frame_sampler, p.xy, 0.0);
            }";
        let mut module = naga::front::wgsl::parse_str(source).unwrap();
        let flags = naga::valid::ValidationFlags::all() - naga::valid::ValidationFlags::BINDINGS;
        let info = naga::valid::Validator::new(flags, Default::default())
            .validate(&module)
            .unwrap();
        for (_, var) in module.global_variables.iter_mut() {
            var.binding = Some(naga::ResourceBinding {
                group: 0,
                binding: 0,
            });
        }
        let mut words = spv::write_vec(&module, &info, &spv::Options::default(), None).unwrap();
        super::combine(&mut words, 0, 0);
        let all = super::instructions(&words);
        let op = |code| all.iter().filter(|i| i[0] & 0xffff == code).count();
        assert_eq!(op(super::OP_SAMPLED_IMAGE), 0);
        assert_eq!(op(super::OP_VARIABLE), 3);
        assert_eq!(op(super::OP_IMAGE), 1);
        assert_eq!(op(super::OP_TYPE_POINTER), 5);
    }

    #[test]
    fn stage_without_the_texture_is_left_alone() {
        let source = "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }";
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let info = naga::valid::Validator::new(Default::default(), Default::default())
            .validate(&module)
            .unwrap();
        let mut words = spv::write_vec(&module, &info, &spv::Options::default(), None).unwrap();
        let before = words.clone();
        super::combine(&mut words, 0, 0);
        assert_eq!(words, before);
    }
}
