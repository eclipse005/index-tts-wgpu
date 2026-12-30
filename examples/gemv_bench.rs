//! cargo run --release --example gemv_bench -- [--device integrated]
//! Repeated dispatches of resident weights. Effective bandwidth counts W once.
//! The decode estimate excludes attention, other ops, host work and weight packing.
use anyhow::{ensure, Result};
use index_tts_wgpu::{
    gpu::{
        bindings::make_bind_group,
        device::{open_device, DeviceState},
        readback::{download_f32, ReadbackLabel},
        shaders::validate_shader,
    },
    nn::{f16_to_f32, f32_to_f16},
};
use std::time::Instant;
use wgpu::{util::DeviceExt, BufferUsages as Usage};

macro_rules! shader {
    ($name:literal) => {
        include_str!(concat!("../src/shaders/nn/gemv16", $name, ".wgsl"))
    };
}

struct Kernel {
    name: &'static str,
    cols: u32,
    rm: bool,
    pipeline: wgpu::ComputePipeline,
}

// Number lanes explicitly, since subgroup order need not match local indices.
// Merge splits within each subgroup, then finish across subgroups via shared memory.
fn subgroup(src: &str, rm: bool, multi: bool) -> String {
    let (prefix, reduction) = src.split_once("// Reduce the 32 partial sums.").unwrap();
    let prefix = prefix.replace(
        "@builtin(local_invocation_index) tid: u32) {",
        "@builtin(subgroup_id) sg: u32, @builtin(subgroup_invocation_id) lane: u32,
         @builtin(subgroup_size) width: u32) {
    let tid = sg * width + lane;",
    );
    let step = if rm { 1 } else { 8 };
    // Naga 30 rejects the WGSL "enable subgroups;" directive. wgpu enables
    // the builtins through Features::SUBGROUP on the requested device.
    let mut code = format!(
        "{prefix}
    let merged = clamp(width / {step}u, 1u, 32u);
    for (var d = 1u; d < merged; d *= 2u) {{\n"
    );
    for r in 0..if multi && !rm { 4 } else { 1 } {
        code.push_str(&format!(
            "        a{r} += subgroupShuffleXor(a{r}, d * {step}u);\n"
        ));
    }
    code.push_str("    }");
    code.push_str(&reduction.replace(
        "var j = 1u; j < 32u; j++",
        "var j = merged; j < 32u; j += merged",
    ));
    code
}

fn subgroup_add(src: &str) -> String {
    index_tts_wgpu::nn::gemv_rm_subgroup_wgsl(src)
}

fn kernels(dev: &DeviceState, multi: bool) -> Result<Vec<Kernel>> {
    let (base, fast, rm) = if multi {
        (shader!("_m4"), shader!("_m4_fast"), shader!("_m4_rm"))
    } else {
        (shader!(""), shader!("_t1_fast"), shader!("_t1_rm"))
    };
    let mut specs = vec![
        ("base", if multi { 64 } else { 128 }, false, base.to_owned()),
        ("fast", 16, false, fast.to_owned()),
        ("rm", 4, true, rm.to_owned()),
    ];
    if dev.report.subgroups && dev.device.features().contains(wgpu::Features::SUBGROUP) {
        specs.push(("fastSG", 16, false, subgroup(fast, false, multi)));
        specs.push(("rmSG", 4, true, subgroup(rm, true, multi)));
        specs.push(("rmSGAdd", 4, true, subgroup_add(rm)));
    }
    specs
        .into_iter()
        .map(|(name, cols, rm, src)| {
            let bytes = validate_shader(name, &src)?;
            let dims = naga::front::wgsl::parse_str(&src)?.entry_points[0].workgroup_size;
            ensure!(dims.iter().product::<u32>() <= 256);
            println!(
                "M{} {name} WG={dims:?} shared={bytes} B",
                if multi { "1-4" } else { "1" }
            );
            let module = dev
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            let pipeline = dev
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            Ok(Kernel {
                name,
                cols,
                rm,
                pipeline,
            })
        })
        .collect()
}

struct Job<'a> {
    kernel: &'a Kernel,
    group: wgpu::BindGroup,
    y: wgpu::Buffer,
    grid: u32,
}

impl Job<'_> {
    fn run(&self, dev: &DeviceState, count: u32) -> Result<f64> {
        let mut encoder = dev.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernel.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            for _ in 0..count {
                pass.dispatch_workgroups(self.grid, 1, 1);
            }
        }
        let commands = encoder.finish();
        let start = Instant::now();
        dev.queue.submit(Some(commands));
        dev.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(start.elapsed().as_secs_f64() * 1000. / count as f64)
    }
}

#[derive(Default)]
struct Errors {
    abs: f64,
    rel: f64,
}
impl Errors {
    fn check(&mut self, name: &str, got: &[f32], reference: &[f32]) -> Result<()> {
        ensure!(got.len() == reference.len());
        let (mut sq, mut norm) = (0., 0.);
        for (&a, &b) in got.iter().zip(reference) {
            ensure!(a.is_finite(), "{name} missing or nonfinite result");
            let d = a as f64 - b as f64;
            self.abs = self.abs.max(d.abs());
            sq += d * d;
            norm += (b as f64).powi(2);
        }
        self.rel = self.rel.max((sq / norm).sqrt());
        ensure!(
            self.abs < 1e-4 && self.rel < 1e-4,
            "{name} abs={} rel={}",
            self.abs,
            self.rel
        );
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let spec = match &args[..] {
        [] => None,
        [flag, value] if flag == "--device" => Some(value.as_str()),
        _ => anyhow::bail!("usage: gemv_bench [--device selector]"),
    };
    let dev = open_device(spec)?;
    println!("{}", dev.report.summary());
    let single = kernels(&dev, false)?;
    let multi = kernels(&dev, true)?;
    let mut totals = vec![vec![0.; single.len()]; 2];
    let mut cpu_err = Errors::default();
    let mut base_err = Errors::default();
    let buffer = |contents: &[u8], usage| {
        dev.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
    };
    let mut seed = 17u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    println!("shape K N M kernel median_ms GB/s speedup");
    for (shape, k, n) in [
        ("c_attn", 1280usize, 3840usize),
        ("c_proj", 1280, 1280),
        ("c_fc", 1280, 5120),
        ("c_mlp", 5120, 1280),
        ("mel_head", 1280, 8194),
    ] {
        let npad = n.next_multiple_of(4);
        let x: Vec<_> = (0..4 * k).map(|_| sample()).collect();
        let b: Vec<_> = (0..npad).map(|_| sample()).collect();
        let rm: Vec<_> = (0..n * k).map(|_| f32_to_f16(sample() * 0.04)).collect();
        let mut kn = vec![0u16; npad * k];
        let mut reference = vec![0f32; 4 * n];
        for c in 0..n {
            let mut sums = [b[c] as f64; 4];
            for i in 0..k {
                let h = rm[c * k + i];
                kn[i * npad + c] = h;
                let w = f16_to_f32(h) as f64;
                for r in 0..4 {
                    sums[r] += x[r * k + i] as f64 * w;
                }
            }
            for r in 0..4 {
                reference[r * n + c] = sums[r] as f32;
            }
        }
        let xb = buffer(bytemuck::cast_slice(&x), Usage::STORAGE);
        let bb = buffer(bytemuck::cast_slice(&b), Usage::STORAGE);
        let wb = buffer(bytemuck::cast_slice(&kn), Usage::STORAGE);
        let rb = buffer(bytemuck::cast_slice(&rm), Usage::STORAGE);
        for m in [1usize, 3, 2, 4] {
            let params = |rows: u32| {
                buffer(
                    bytemuck::cast_slice(&[n as u32, k as u32, (npad / 2) as u32, rows]),
                    Usage::UNIFORM,
                )
            };
            let p = params(if m == 1 { 0 } else { m as u32 });
            let one = params(1);
            let make_job = |kernel: &Kernel, p: &wgpu::Buffer| {
                let y = buffer(
                    bytemuck::cast_slice(&vec![f32::NAN; m * npad]),
                    Usage::STORAGE | Usage::COPY_SRC,
                );
                let group = make_bind_group(
                    &dev.device,
                    &kernel.pipeline.get_bind_group_layout(0),
                    kernel.name,
                    &[p, &xb, if kernel.rm { &rb } else { &wb }, &bb, &y],
                );
                (group, y)
            };
            let family = if m == 1 { &single } else { &multi };
            let mut jobs = Vec::new();
            let mut baseline = Vec::new();
            for (kernel, uniform) in family
                .iter()
                .map(|v| (v, &p))
                .chain(multi.iter().skip(1).filter(|_| m == 1).map(|v| (v, &one)))
            {
                let (group, y) = make_job(kernel, uniform);
                let job = Job {
                    kernel,
                    group,
                    y,
                    grid: (n as u32).div_ceil(kernel.cols),
                };
                job.run(&dev, 3)?;
                let data = download_f32(
                    &dev.device,
                    &dev.queue,
                    &job.y,
                    0,
                    m * npad,
                    ReadbackLabel {
                        resource: kernel.name,
                        error_prefix: "gemv ",
                        callback_with_source: true,
                    },
                )?;
                let got: Vec<f32> = data
                    .chunks_exact(npad)
                    .flat_map(|row| row[..n].iter().copied())
                    .collect();
                cpu_err.check(kernel.name, &got, &reference[..m * n])?;
                if baseline.is_empty() {
                    baseline = got;
                } else {
                    base_err.check(kernel.name, &got, &baseline)?;
                }
                // Extra M=1 checks of the batched family are verification only.
                if jobs.len() < family.len() {
                    jobs.push(job);
                }
            }
            if m == 2 || m == 4 {
                continue;
            }
            let mut samples = vec![Vec::new(); jobs.len()];
            for round in 0..9 {
                for offset in 0..jobs.len() {
                    let j = (round + offset) % jobs.len();
                    samples[j].push(jobs[j].run(&dev, 32)?);
                }
            }
            let mut base = 0.;
            for (j, times) in samples.iter_mut().enumerate() {
                times.sort_by(f64::total_cmp);
                let ms = times[times.len() / 2];
                if j == 0 {
                    base = ms;
                }
                totals[m / 2][j] += ms * if shape == "mel_head" { 1. } else { 24. };
                println!(
                    "{shape} {k} {n} {m} {} {ms:.5} {:.2} {:.2}x",
                    family[j].name,
                    (2 * n * k) as f64 / ms / 1e6,
                    base / ms
                );
            }
        }
    }
    for (i, row) in totals.iter().enumerate() {
        for (j, ms) in row.iter().enumerate() {
            println!(
                "M={} {} 24 layers + head {:.4} ms {:.2} tok/s {:.2}x",
                i * 2 + 1,
                single[j].name,
                ms,
                1000. / ms,
                row[0] / ms
            );
        }
    }
    for (name, e) in [("CPU", cpu_err), ("baseline", base_err)] {
        println!(
            "M=1..4 worst vs {name}: max_abs={:.4e} rel_l2={:.4e}",
            e.abs, e.rel
        );
    }
    Ok(())
}
