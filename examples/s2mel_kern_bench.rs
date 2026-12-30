//! cargo run --release --example s2mel_kern_bench -- [--device integrated]
//! Wall-clock medians include submission and completion, amortized across dispatches.
use anyhow::{ensure, Result};
use index_tts_wgpu::{
    gpu::{
        bindings::make_bind_group,
        device::{open_device, DeviceState},
        readback::{download_f32, ReadbackLabel},
        shaders::validate_shader,
    },
    nn::f32_to_f16,
};
use std::time::Instant;
use wgpu::{util::DeviceExt, BufferUsages as Usage};

macro_rules! shader {
    ($name:literal) => {
        include_str!(concat!("../src/shaders/nn/", $name, ".wgsl"))
    };
}

struct Kernel {
    name: &'static str,
    tile: (u32, u32),
    threads: u32,
    bytes: u32,
    pipeline: wgpu::ComputePipeline,
}

fn kernels(dev: &DeviceState, taps: u32, residual: bool) -> Result<Vec<Kernel>> {
    let half = dev.report.shader_f16 && dev.device.features().contains(wgpu::Features::SHADER_F16);
    let mut specs = match taps {
        1 => vec![
            if half {
                (
                    "prod-f16",
                    shader!("gemm16_dense_f16_64x128"),
                    (64, 128),
                    256,
                )
            } else {
                ("prod", shader!("gemm16_dense_64x128"), (64, 128), 256)
            },
            ("G", shader!("gemm16_dense_v2"), (128, 128), 256),
            ("S", shader!("gemm16_dense_small_v2"), (64, 128), 128),
        ],
        5 => vec![
            ("prod", shader!("conv1d_k5_reflect"), (64, 64), 128),
            ("C", shader!("conv1d_k5_reflect_v2"), (64, 128), 256),
        ],
        _ => vec![
            ("prod", shader!("attn_qkv_dit"), (8, 0), 64),
            ("A", shader!("attn_qkv_dit_v2"), (16, 0), 64),
            ("R", shader!("attn_qkv_dit_reduce_v2"), (16, 0), 64),
        ],
    };
    if half {
        specs.push(match taps {
            1 => ("Gh", shader!("gemm16_dense_f16_v2"), (128, 128), 256),
            5 => ("Ch", shader!("conv1d_k5_reflect_f16_v2"), (64, 128), 256),
            _ => ("Ah", shader!("attn_qkv_dit_f16_v2"), (16, 0), 64),
        });
    }
    specs
        .into_iter()
        .map(|(name, src, tile, threads)| {
            let bytes = validate_shader(name, src)?;
            ensure!(threads <= 256);
            let mut constants = vec![];
            if taps != 0 {
                constants.push(("add_residual", residual as u8 as f64));
            }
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
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                });
            Ok(Kernel {
                name,
                tile,
                threads,
                bytes,
                pipeline,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    batch: u32,
    m: u32,
    k: u32,
    n: u32,
    taps: u32,
}

struct Inputs {
    x: Vec<f32>,
    w: Vec<u16>,
    bias: Vec<f32>,
    initial: Vec<f32>,
}

impl Inputs {
    fn new(s: Shape) -> Self {
        let mut state = 123456789u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        };
        Self {
            x: (0..s.batch * s.m * s.k)
                .map(|_| sample() * if s.taps == 0 { 1.75 } else { 1.0 })
                .collect(),
            w: (0..s.taps * s.k * s.n)
                .map(|_| f32_to_f16(sample() * 0.05))
                .collect(),
            bias: (0..s.n).map(|_| sample()).collect(),
            initial: (0..s.batch * s.m * s.n).map(|_| sample()).collect(),
        }
    }
}

struct Job<'a> {
    kernel: &'a Kernel,
    group: wgpu::BindGroup,
    y: wgpu::Buffer,
    grid: (u32, u32, u32),
}

impl<'a> Job<'a> {
    fn new(dev: &DeviceState, kernel: &'a Kernel, s: Shape, input: &Inputs) -> Self {
        let buffer = |contents: &[u8], usage| {
            dev.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(kernel.name),
                    contents,
                    usage,
                })
        };

        let params = [s.m, s.n, s.k, s.taps, 1, s.taps / 2];
        let p = buffer(bytemuck::cast_slice(&params), Usage::UNIFORM);
        let x = buffer(bytemuck::cast_slice(&input.x), Usage::STORAGE);
        let y = buffer(
            bytemuck::cast_slice(&input.initial),
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let layout = kernel.pipeline.get_bind_group_layout(0);
        let (group, grid) = if s.taps == 0 {
            (
                make_bind_group(&dev.device, &layout, kernel.name, &[&p, &x, &y]),
                (s.m.div_ceil(kernel.tile.0), 8, s.batch),
            )
        } else {
            let w = buffer(bytemuck::cast_slice(&input.w), Usage::STORAGE);
            let b = buffer(bytemuck::cast_slice(&input.bias), Usage::STORAGE);
            (
                make_bind_group(&dev.device, &layout, kernel.name, &[&p, &x, &w, &b, &y]),
                (
                    s.n.div_ceil(kernel.tile.1),
                    s.m.div_ceil(kernel.tile.0),
                    s.batch,
                ),
            )
        };
        Self {
            kernel,
            group,
            y,
            grid,
        }
    }
    fn run(&self, dev: &DeviceState, count: u32) -> Result<f64> {
        let mut encoder = dev.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kernel.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            for _ in 0..count {
                pass.dispatch_workgroups(self.grid.0, self.grid.1, self.grid.2);
            }
        }
        let commands = encoder.finish();
        let start = Instant::now();
        dev.queue.submit(Some(commands));
        dev.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok(start.elapsed().as_secs_f64() * 1e3 / count as f64)
    }

    fn output(&self, dev: &DeviceState, s: Shape) -> Result<Vec<f32>> {
        self.run(dev, 1)?;
        let data = download_f32(
            &dev.device,
            &dev.queue,
            &self.y,
            0,
            (s.batch * s.m * s.n) as usize,
            ReadbackLabel {
                resource: self.kernel.name,
                error_prefix: "bench ",
                callback_with_source: true,
            },
        )?;
        Ok(data)
    }
}
fn errors(got: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    ensure!(got.len() == expected.len());
    let (mut max, mut diff, mut norm) = (0.0f64, 0.0, 0.0);
    for (&v, &r) in got.iter().zip(expected) {
        ensure!(v.is_finite() && r.is_finite(), "nonfinite result");
        let d = v as f64 - r as f64;
        max = max.max(d.abs());
        diff += d * d;
        norm += (r as f64).powi(2);
    }
    Ok((max, (diff / norm.max(1e-30)).sqrt()))
}

fn suite(dev: &DeviceState, taps: u32, residual: bool) -> Result<()> {
    let list = kernels(dev, taps, residual)?;
    println!("taps={taps} residual={residual}");
    let mut worst = vec![(0f64, 0f64); list.len()];
    let cases = match taps {
        1 => vec![
            (948, 512, 1536),
            (948, 1536, 512),
            (948, 512, 512),
            (1500, 512, 1536),
        ],
        5 => vec![(280, 512, 1024), (600, 512, 1024)],
        _ => vec![(474, 1536, 512), (1000, 1536, 512)],
    };
    let edges = if taps == 0 {
        vec![(1, 1536, 512), (67, 1536, 512), (130, 1536, 512)]
    } else {
        vec![(1, 20, 132), (67, 20, 132), (130, 20, 132), (474, 20, 132)]
    };
    for (timed, shapes) in [(false, edges), (true, cases)] {
        for (m, k, n) in shapes {
            let s = Shape {
                batch: if timed && taps == 1 { 1 } else { 2 },
                m,
                k,
                n,
                taps,
            };
            let input = Inputs::new(s);
            let jobs: Vec<_> = list
                .iter()
                .map(|ker| Job::new(dev, ker, s, &input))
                .collect();
            let reference = jobs[0].output(dev, s)?;
            for (job, pair) in jobs.iter().zip(&mut worst).skip(1) {
                let (a, l) = errors(&job.output(dev, s)?, &reference)?;
                ensure!(l < 1e-3, "{} {s:?} abs={a} rel={l}", job.kernel.name);
                pair.0 = pair.0.max(a);
                pair.1 = pair.1.max(l);
            }
            if !timed {
                continue;
            }
            let count = if taps == 0 && m >= 1000 { 4 } else { 12 };
            let mut samples = vec![vec![]; jobs.len()];
            for job in &jobs {
                job.run(dev, count)?;
            }
            for round in 0..9 {
                for j in 0..jobs.len() {
                    let i = (round + j) % jobs.len();
                    samples[i].push(jobs[i].run(dev, count)?);
                }
            }
            let ops = if taps == 0 {
                4. * 512. * m as f64 * m as f64
            } else {
                2. * m as f64 * k as f64 * n as f64 * taps as f64
            } * s.batch as f64;
            let mut baseline = 0.;
            print!("{m}/{k}/{n}");
            for (ker, times) in list.iter().zip(&mut samples) {
                times.sort_by(f64::total_cmp);
                let ms = times[4];
                if baseline == 0. {
                    baseline = ms;
                }
                print!(
                    " {} {ms:.5} {:.3} {:.3}x",
                    ker.name,
                    ops / ms / 1e9,
                    baseline / ms
                );
            }
            println!();
        }
    }
    for (ker, (a, l)) in list.iter().zip(worst) {
        println!(
            "{} {}B wg={} max_abs={a} rel_l2={l}",
            ker.name, ker.bytes, ker.threads
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let selector = match (args.next().as_deref(), args.next(), args.next()) {
        (None, None, None) => None,
        (Some("--device"), Some(s), None) => Some(s),
        _ => anyhow::bail!("usage: s2mel_kern_bench [--device <selector>]"),
    };
    let dev = open_device(selector.as_deref())?;
    println!("{}", dev.report.summary());

    println!("m/k/n kernel median_ms TFLOP/s speedup (attention counts QK and PV)");
    for taps in [1, 5, 0] {
        suite(&dev, taps, false)?;
        if taps != 0 {
            suite(&dev, taps, true)?;
        }
    }
    Ok(())
}
